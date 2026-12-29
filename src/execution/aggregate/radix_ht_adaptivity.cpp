#include "duckdb/execution/aggregate/radix_ht_adaptivity.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/helper.hpp"
#include "duckdb/common/limits.hpp"
#include "duckdb/execution/aggregate/aggregate_input_spilling.hpp"
#include "duckdb/execution/aggregate/radix_ht_sink_state.hpp"
#include "duckdb/main/client_context.hpp"

namespace duckdb {

bool RadixHTAdaptivity::CanGrowLive(const RadixHTConfig &config) {
	// At the minimum useful reduction, would one full table save the cost of a replacement index?
	const auto groups = GroupedAggregateHashTable::ResizeThreshold(config.sink_capacity);
	const auto saved = static_cast<double>(groups) * MINIMUM_LOOKUP_REDUCTION * static_cast<double>(config.row_width);
	return saved >= GROWTH_DUPLICATE_BYTES_FACTOR * static_cast<double>(2 * config.sink_capacity * sizeof(ht_entry_t));
}

RadixHTAdaptivity::SinkResult RadixHTAdaptivity::HandleSinkBoundary(RadixHTGlobalSinkState &gstate,
                                                                    RadixHTLocalSinkState &lstate,
                                                                    const bool memory_pressure) {
	auto &ht = *lstate.ht;
	if (!memory_pressure) {
		if (TryGrow(gstate, lstate)) {
			return SinkResult::GROWN;
		}
		MaybeSkipLookups(gstate, lstate);
	}

	if (gstate.number_of_threads > RadixHTConfig::GROW_STRATEGY_THREAD_THRESHOLD || gstate.external) {
		// Keep the materialized rows and clear only the local pointer table.
		ht.Abandon();
		gstate.ReleasePinned(lstate);
		MaybeResumeLookups(ht);
		return SinkResult::ABANDONED;
	}
	return SinkResult::UNCHANGED;
}

bool RadixHTAdaptivity::TryGrow(RadixHTGlobalSinkState &gstate, RadixHTLocalSinkState &lstate) {
	if (gstate.number_of_threads <= RadixHTConfig::GROW_STRATEGY_THREAD_THRESHOLD || gstate.external) {
		return false;
	}
	auto &ht = *lstate.ht;
	const auto &adaptivity = ht.GetAdaptivityState();
	const auto materialized_count = lstate.GetMaterializedCount();
	if (!adaptivity.HLLEnabled() || (gstate.spill_plan && gstate.StatePressureExceeded(lstate))) {
		return false;
	}

	// Resize can reinsert the pinned rows until the first abandonment.
	const bool fully_indexed = ht.Count() == materialized_count;
	if (fully_indexed &&
	    (!gstate.can_grow_live || adaptivity.LookupsSkipped() || ht.GetAggregateAllocator()->AllocationSize() != 0)) {
		return false;
	}
	const auto group_count =
	    fully_indexed ? materialized_count : MinValue(adaptivity.GetHLLUpperBound(), materialized_count);
	if (group_count == 0) {
		return false;
	}

	if (ht.Capacity() > NumericLimits<idx_t>::Maximum() / (3 * sizeof(ht_entry_t))) {
		return false;
	}
	const auto minimum_capacity = ht.Capacity() * 2;
	auto next_capacity = MaxValue(GroupedAggregateHashTable::GetCapacityForCount(group_count), minimum_capacity);
	if (next_capacity > NumericLimits<idx_t>::Maximum() / sizeof(ht_entry_t)) {
		return false;
	}
	// Without a spill plan the arena stays in memory either way, so it does not count against the growth.
	const auto current_size = gstate.SpillableSize(lstate);
	const auto table_size = next_capacity * sizeof(ht_entry_t);
	if (!fully_indexed) {
		// Without a spill plan a duplicate also re-creates its states in the arena.
		const auto arena_bytes_per_row = gstate.spill_plan
		                                     ? 0.0
		                                     : static_cast<double>(ht.GetAggregateAllocator()->AllocationSize()) /
		                                           static_cast<double>(materialized_count);
		const auto duplicate_bytes_per_row = static_cast<double>(ht.GetLayout().GetRowWidth()) + arena_bytes_per_row;
		const auto duplicate_rows = static_cast<double>(materialized_count - group_count);
		if (duplicate_rows * duplicate_bytes_per_row <
		    GROWTH_DUPLICATE_BYTES_FACTOR * static_cast<double>(table_size)) {
			return false;
		}
	}

	if (table_size > NumericLimits<idx_t>::Maximum() - current_size) {
		return false;
	}
	// The old pointer table remains allocated until the new allocation succeeds.
	const auto desired_size = current_size + table_size;
	if (desired_size > gstate.GetThreadLimit() && desired_size <= gstate.memory_limit / gstate.number_of_threads) {
		const annotated_lock_guard<annotated_mutex> guard {gstate.lock};
		auto &memory_state = *gstate.temporary_memory_state;
		const auto request = desired_size * gstate.number_of_threads;
		const auto doubled_request = request <= NumericLimits<idx_t>::Maximum() / 2 ? request * 2 : request;
		memory_state.SetRemainingSizeAndUpdateReservation(gstate.context.GetContext(),
		                                                  MaxValue(memory_state.GetRemainingSize(), doubled_request));
	}
	// If the minimum reservation exceeds the pool, other workers may need to evict these rows.
	if (fully_indexed && gstate.temporary_memory_state->GetReservation() > gstate.memory_limit) {
		return false;
	}
	if (fully_indexed) {
		if (!gstate.TryReservePinned(lstate, desired_size)) {
			return false;
		}
	} else {
		const auto thread_limit = gstate.GetThreadLimit();
		while (next_capacity >= minimum_capacity) {
			if (current_size <= thread_limit && next_capacity <= (thread_limit - current_size) / sizeof(ht_entry_t)) {
				break;
			}
			next_capacity /= 2;
		}
		if (next_capacity < minimum_capacity) {
			return false;
		}
		ht.Abandon();
		gstate.ReleasePinned(lstate);
	}
	try {
		ht.Resize(next_capacity);
	} catch (const OutOfMemoryException &) {
		// A failure during reinsertion leaves a partially populated index.
		if (ht.Capacity() == next_capacity) {
			throw;
		}
		// Other operators may consume the reservation before the allocation succeeds.
		ht.EnableHLL(false);
		return false;
	}
	if (!fully_indexed) {
		ht.ResumeLookups();
	}
	lstate.local_sink_capacity = next_capacity;
	return true;
}

void RadixHTAdaptivity::MaybeSkipLookups(const RadixHTGlobalSinkState &gstate, const RadixHTLocalSinkState &lstate) {
	auto &ht = *lstate.ht;
	const auto &state = ht.GetAdaptivityState();
	// Retries run at table boundaries, so keep each append-only fill within the retry window.
	if (state.LookupsSkipped() || gstate.number_of_threads <= RadixHTConfig::GROW_STRATEGY_THREAD_THRESHOLD ||
	    GroupedAggregateHashTable::ResizeThreshold(ht.Capacity()) > MAX_LOOKUP_RETRY_ROWS) {
		return;
	}

	const auto cycle_input = state.GetCycleInputCount();
	D_ASSERT(cycle_input >= ht.Count());
	if (cycle_input == 0) {
		// Failed growth already abandoned this cycle.
		return;
	}
	if (recent_input_rows >= LOOKUP_HISTORY_DECAY_THRESHOLD_ROWS) {
		recent_input_rows /= 2;
		recent_reduced_rows /= 2;
	}
	recent_input_rows += cycle_input;
	recent_reduced_rows += cycle_input - ht.Count();
	if (state.GetSinkCount() < MIN_INPUT_ROWS_BEFORE_LOOKUP_SKIP) {
		return;
	}
	const auto recent_reduction = static_cast<double>(recent_reduced_rows) / static_cast<double>(recent_input_rows);
	const auto reduction = static_cast<double>(cycle_input - ht.Count()) / static_cast<double>(cycle_input);
	if (reduction < MINIMUM_LOOKUP_REDUCTION && recent_reduction < MINIMUM_LOOKUP_REDUCTION) {
		retry_interval_rows = ClampValue(lstate.GetMaterializedCount() / LOOKUP_RETRY_MATERIALIZED_ROWS_DIVISOR,
		                                 MIN_LOOKUP_RETRY_ROWS, MAX_LOOKUP_RETRY_ROWS);
		if (lstate.spilling && gstate.input_spill_plan) {
			// Each retry seals the current partitions. Give narrower rows the same byte budget.
			const auto bytes = retry_interval_rows * gstate.config.row_width;
			retry_interval_rows =
			    MinValue(MAX_LOOKUP_RETRY_ROWS, bytes / gstate.input_spill_plan->layout->GetRowWidth());
		}
		ht.SkipLookups();
	}
}

void RadixHTAdaptivity::MaybeResumeLookups(GroupedAggregateHashTable &ht) const {
	const auto &state = ht.GetAdaptivityState();
	if (state.LookupsSkipped() && state.GetSkippedInputCount() >= retry_interval_rows) {
		ht.ResumeLookups();
	}
}

void RadixHTAdaptivity::Reset() {
	*this = RadixHTAdaptivity();
}

} // namespace duckdb
