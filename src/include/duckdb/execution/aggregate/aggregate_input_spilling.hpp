//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/execution/aggregate/aggregate_input_spilling.hpp
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/radix_partitioning.hpp"

namespace duckdb {

class GroupedAggregateHashTable;
class RadixPartitionedHashTable;
struct RadixHTContribution;

//! Partition the groups, distinct payload columns and hash instead of one state per input.
struct AggregateInputSpillPlan {
public:
	static unique_ptr<AggregateInputSpillPlan> TryCreate(const RadixPartitionedHashTable &table);
	void Replay(ClientContext &context, const RadixPartitionedHashTable &table, GroupedAggregateHashTable &ht,
	            TupleDataCollection &rows, atomic<idx_t> &combined_chunks) const;

public:
	shared_ptr<TupleDataLayout> layout;
	vector<column_t> stored_columns;
	vector<column_t> payload_columns;
	unsafe_vector<idx_t> aggregates;
};

class AggregateInputSpill {
public:
	AggregateInputSpill(ClientContext &context, const AggregateInputSpillPlan &plan, idx_t radix_bits);

public:
	void Append(DataChunk &groups, DataChunk &payload, Vector &hashes);
	void Publish(RadixHTContribution &contribution, GroupedAggregateHashTable &ht);

private:
	const AggregateInputSpillPlan &plan;
	RadixPartitionedTupleData data;
	PartitionedTupleDataAppendState append_state;
	DataChunk chunk;
};

} // namespace duckdb
