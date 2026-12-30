//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/execution/aggregate/radix_ht_adaptivity.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/common.hpp"
#include "duckdb/common/optional_ptr.hpp"

namespace duckdb {

class GroupedAggregateHashTable;
struct RadixHTConfig;
class RadixHTGlobalSinkState;
class RadixHTLocalSinkState;
class Vector;

//! Policy for growth, abandonment and lookups of one local sink HT.
class RadixHTAdaptivity {
public:
	enum class SinkResult { UNCHANGED, ABANDONED, GROWN };

public:
	//! Whether the cost of materializing duplicate states warrants a separate spill layout.
	static bool HasWideRows(const RadixHTConfig &config);
	//! Handle a full local table or memory pressure.
	SinkResult HandleSinkBoundary(RadixHTGlobalSinkState &gstate, RadixHTLocalSinkState &lstate, bool memory_pressure);
	//! Retry at an empty pointer table, using the last spilled chunk if available.
	void MaybeResumeLookups(GroupedAggregateHashTable &ht, optional_ptr<const Vector> hashes = nullptr) const;
	void Reset();

	//! Minimum cumulative input before lookups may first be skipped
	static constexpr idx_t MIN_INPUT_ROWS_BEFORE_LOOKUP_SKIP = 1024ULL * 1024;
	//! Minimum interval between scheduled lookup retries
	static constexpr idx_t MIN_LOOKUP_RETRY_ROWS = 128ULL * 1024;

private:
	//! Grow a profitable table within the memory budget, resuming lookups on success.
	static bool TryGrow(RadixHTGlobalSinkState &gstate, RadixHTLocalSinkState &lstate);
	//! Consider skipping lookups using the completed cycle, before abandonment.
	void MaybeSkipLookups(const RadixHTGlobalSinkState &gstate, const RadixHTLocalSinkState &lstate);

private:
	static constexpr idx_t LOOKUP_HISTORY_DECAY_THRESHOLD_ROWS = 128ULL * 1024;
	static constexpr idx_t MAX_LOOKUP_RETRY_ROWS = 1024ULL * 1024;
	static constexpr idx_t LOOKUP_RETRY_MATERIALIZED_ROWS_DIVISOR = 8;
	static constexpr double GROWTH_DUPLICATE_BYTES_FACTOR = 1.0;
	static constexpr double MINIMUM_LOOKUP_REDUCTION = 0.05;

private:
	//! Decayed observations from completed lookup-enabled cycles
	idx_t recent_input_rows = 0;
	idx_t recent_reduced_rows = 0;
	//! Input rows before retrying, chosen when skipping starts
	idx_t retry_interval_rows = MIN_LOOKUP_RETRY_ROWS;
};

} // namespace duckdb
