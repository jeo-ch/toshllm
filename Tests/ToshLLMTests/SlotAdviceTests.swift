// ToshLLM - run LLMs locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import XCTest
@testable import ToshLLM

/// Strata's second-slot advice: it speaks only while one slot is configured,
/// and the KV figure it shows follows the model's own header, so the cost the
/// user reads is the cost the engine would hold.
final class SlotAdviceTests: XCTestCase {
    private var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("slot-advice-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    func testTheAdviceSpeaksOnlyWhileOneSlotIsConfigured() {
        XCTAssertTrue(SlotAdvice.shows(parallelSlots: 1))
        XCTAssertTrue(SlotAdvice.shows(parallelSlots: 0), "no flag leaves the engine's own single slot")
        XCTAssertFalse(SlotAdvice.shows(parallelSlots: 2))
        XCTAssertFalse(SlotAdvice.shows(parallelSlots: 8))
    }

    func testAnUnreadableModelOrContextYieldsNoFigure() {
        XCTAssertNil(SlotAdvice.slotKVBytes(modelPath: "", contextTokens: 4096))
        XCTAssertNil(SlotAdvice.slotKVBytes(modelPath: "/tmp/absent-\(UUID().uuidString).gguf", contextTokens: 4096))
        XCTAssertNil(SlotAdvice.slotKVBytes(modelPath: "/tmp/whatever.gguf", contextTokens: 0))
    }

    func testTheFigureFollowsTheHeaderAndTheContext() throws {
        let model = dir.appendingPathComponent("kv-fixture.gguf")
        try writeKVFixture(model)
        // 32 layers x 8 KV heads x (128+128) x 2 bytes = 128 KiB per token
        XCTAssertEqual(SlotAdvice.slotKVBytes(modelPath: model.path, contextTokens: 1), 131_072)
        XCTAssertEqual(SlotAdvice.slotKVBytes(modelPath: model.path, contextTokens: 4096), 536_870_912)
    }

    func testAFileWithoutTheHeaderKeysYieldsNoFigure() throws {
        let model = dir.appendingPathComponent("no-kv-header.gguf")
        try Data("GGUF-not-really-a-model".utf8).write(to: model)
        XCTAssertNil(SlotAdvice.slotKVBytes(modelPath: model.path, contextTokens: 4096))
    }

    func testTheFormattedCostReadsLikeTheRestOfTheApp() {
        let text = SlotAdvice.formattedBytes(1_073_741_824)
        XCTAssertFalse(text.isEmpty)
        XCTAssertTrue(text.lowercased().contains("gb"), text)
    }

    /// The metadata `ModelSpec.kvBytesPerToken` reads: layers, KV heads and the
    /// K/V head lengths, all uint32 under any architecture prefix.
    private func writeKVFixture(_ url: URL, layers: UInt32 = 32, headsKV: UInt32 = 8,
                                keyLen: UInt32 = 128, valueLen: UInt32 = 128) throws {
        var data = Data("GGUF".utf8)
        func u32(_ value: UInt32) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        func u64(_ value: UInt64) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        func string(_ value: String) {
            u64(UInt64(value.utf8.count)); data.append(contentsOf: value.utf8)
        }
        let values: [(String, UInt32)] = [
            ("test.block_count", layers),
            ("test.attention.head_count_kv", headsKV),
            ("test.attention.key_length", keyLen),
            ("test.attention.value_length", valueLen),
        ]
        u32(3)
        u64(0)
        u64(UInt64(values.count))
        for (key, value) in values {
            string(key); u32(4); u32(value)
        }
        try data.write(to: url)
    }
}
