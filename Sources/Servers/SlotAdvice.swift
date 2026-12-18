// ToshLLM - run LLMs locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import Foundation

/// Strata's second-slot advice, scaled to ToshLLM.
///
/// One slot means every side request — the compaction summary, another
/// conversation — replaces the cached one, and the next turn reads the whole
/// history again. Strata measured that workload's first token at 2.2-2.4 s
/// where a second slot holding the chat kept it at 0.17-0.22 s. The advice
/// speaks only while a single slot is configured, and states the KV bytes the
/// extra conversation would hold instead of hiding the cost.
enum SlotAdvice {
    /// True while the server would run one slot. Zero leaves the flag out and
    /// the engine's own default is one slot as well.
    static func shows(parallelSlots: Int) -> Bool { parallelSlots <= 1 }

    /// The KV bytes one more active conversation holds at `contextTokens`, or
    /// nil when the model or the context cannot be read. Both K and V count at
    /// f16; a quantized cache type only makes the figure an upper bound.
    static func slotKVBytes(modelPath: String, contextTokens: Int) -> Int64? {
        guard contextTokens > 0, !modelPath.isEmpty else { return nil }
        let perToken = ModelSpec.kvBytesPerToken(atPath: modelPath)
        guard perToken > 0 else { return nil }
        return Int64((perToken * Double(contextTokens)).rounded())
    }

    /// The cost as the user reads it.
    static func formattedBytes(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .binary
        return formatter.string(fromByteCount: bytes)
    }
}
