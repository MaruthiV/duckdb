#include "duckdb/execution/aggregate/aggregate_input_spilling.hpp"

#include "duckdb/execution/aggregate/radix_ht_contribution.hpp"
#include "duckdb/execution/aggregate_hashtable.hpp"
#include "duckdb/execution/radix_partitioned_hashtable.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/storage/buffer_manager.hpp"

namespace duckdb {

unique_ptr<AggregateInputSpillPlan> AggregateInputSpillPlan::TryCreate(const RadixPartitionedHashTable &table) {
	const auto &layout = table.GetLayout();
	if (!layout.AggregateCount() || layout.HasDestructor()) {
		return nullptr;
	}
	for (auto &aggr : layout.GetAggregates()) {
		if (aggr.IsDistinct() || !aggr.function.HasGetStateTypeCallback() ||
		    aggr.function.GetOrderDependent() != AggregateOrderDependent::NOT_ORDER_DEPENDENT ||
		    aggr.function.GetStability() == FunctionStability::VOLATILE) {
			return nullptr;
		}
	}
	for (auto &type : table.op.payload_types) {
		if (!TypeIsConstantSize(type.InternalType())) {
			return nullptr;
		}
	}

	auto plan = make_uniq<AggregateInputSpillPlan>();
	auto types = table.group_types;
	const auto store = [&] {
		const auto idx = plan->payload_columns.size();
		plan->stored_columns.push_back(idx);
		types.push_back(table.op.payload_types[idx]);
		return types.size() - 1;
	};
	// Multiple aggregates can read the same projected input column.
	unordered_map<idx_t, column_t> inputs;
	for (idx_t i = 0; i < table.op.bindings.size(); i++) {
		auto &binding = table.op.bindings[i];
		plan->aggregates.push_back(i);
		for (auto &child : binding->GetChildren()) {
			if (child->GetExpressionType() != ExpressionType::BOUND_REF) {
				return nullptr;
			}
			const auto index = child->Cast<BoundReferenceExpression>().Index();
			auto entry = inputs.emplace(index, 0);
			if (entry.second) {
				entry.first->second = store();
			}
			plan->payload_columns.push_back(entry.first->second);
		}
	}
	// Filter columns already have one payload slot per distinct filter.
	while (plan->payload_columns.size() < table.op.payload_types.size()) {
		plan->payload_columns.push_back(store());
	}
	types.push_back(LogicalType::HASH);
	plan->layout = make_shared_ptr<TupleDataLayout>();
	plan->layout->Initialize(std::move(types), TupleDataValidityType::CAN_HAVE_NULL_VALUES);
	// Allow for scattering and gathering the extra columns.
	if (plan->layout->GetRowWidth() > layout.GetRowWidth() / 2) {
		return nullptr;
	}
	return plan;
}

AggregateInputSpill::AggregateInputSpill(ClientContext &context, const AggregateInputSpillPlan &plan_p,
                                         idx_t radix_bits)
    : plan(plan_p), data(BufferManager::GetBufferManager(context), plan.layout, MemoryTag::HASH_TABLE, radix_bits,
                         plan.layout->ColumnCount() - 1, context) {
	chunk.InitializeEmpty(plan.layout->GetTypes());
	data.InitializeAppendState(append_state);
}

void AggregateInputSpill::Append(DataChunk &groups, DataChunk &payload, Vector &hashes) {
	chunk.Reference(groups);
	idx_t column = groups.ColumnCount();
	for (auto idx : plan.stored_columns) {
		chunk.data[column++].Reference(payload.data[idx]);
	}
	chunk.data[column].Reference(hashes);
	data.Append(append_state, chunk);
}

void AggregateInputSpill::Publish(RadixHTContribution &contribution, GroupedAggregateHashTable &ht) {
	data.FlushAppendState(append_state);
	auto allocators = make_shared_ptr<AggregateData::Allocators>();
	allocators->push_back(ht.GetAggregateAllocator());
	for (idx_t i = 0; i < data.PartitionCount(); i++) {
		auto &rows = data.GetPartitions()[i];
		if (rows->Count()) {
			auto input = make_uniq<AggregateData>(allocators);
			input->TakeRows(std::move(rows));
			contribution.Append({data.GetRadixBits(), i, std::move(input)});
		}
	}
}

void AggregateInputSpillPlan::Replay(ClientContext &context, const RadixPartitionedHashTable &table,
                                     GroupedAggregateHashTable &ht, TupleDataCollection &rows,
                                     atomic<idx_t> &combined_chunks) const {
	D_ASSERT(&rows.GetLayout() == layout.get());
	TupleDataScanState scan;
	DataChunk chunk, groups, payload;
	rows.InitializeScan(scan, TupleDataPinProperties::DESTROY_AFTER_DONE);
	rows.InitializeScanChunk(scan, chunk);
	groups.InitializeEmpty(table.group_types);
	payload.InitializeEmpty(table.op.payload_types);
	while (rows.Scan(scan, chunk)) {
		context.FastInterruptCheck();
		for (idx_t i = 0; i < groups.ColumnCount(); i++) {
			groups.data[i].Reference(chunk.data[i]);
		}
		groups.SetChildCardinality(chunk.size());
		payload.ReferenceColumns(chunk, payload_columns);
		ht.AddChunk(groups, chunk.data.back(), payload, aggregates);
		combined_chunks.fetch_add(1, std::memory_order_relaxed);
	}
}

} // namespace duckdb
