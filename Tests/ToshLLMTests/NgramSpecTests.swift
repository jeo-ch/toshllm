// ToshLLM - run LLMs locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import XCTest
@testable import ToshLLM

/// Ngram prompt-lookup speculation is opt-in per model and shares the engine's
/// one `--spec-type` with MTP and DFlash. These tests pin the wiring: the
/// default stays off, enabling it changes the launch arguments and the router
/// preset, and the two toggles retire each other instead of silently competing.
final class NgramSpecTests: XCTestCase {
    private let modelPath = "/tmp/ngram-spec-model.gguf"
    private var previousNgram: [String] = []
    private var previousMTPDisabled: [String] = []

    override func setUp() {
        previousNgram = UserDefaults.standard.stringArray(forKey: SettingsKeys.ngramEnabledModels) ?? []
        previousMTPDisabled = UserDefaults.standard.stringArray(forKey: SettingsKeys.mtpDisabledModels) ?? []
    }

    override func tearDown() {
        UserDefaults.standard.set(previousNgram, forKey: SettingsKeys.ngramEnabledModels)
        UserDefaults.standard.set(previousMTPDisabled, forKey: SettingsKeys.mtpDisabledModels)
    }

    private func makeSettings() -> ServerSettings {
        ServerSettings(serverBinary: "/usr/bin/true", modelPath: modelPath, port: 8080,
                       ngl: 99, ncmoe: 24, ctx: 16384, threads: 6, flashAttn: "auto",
                       noMmap: true, jinja: true,
                       vramReserveMB: 1024, gpuIndex: -1, extraArgs: "",
                       cacheTypeK: "f16", cacheTypeV: "f16", mlock: false)
    }

    func testNgramStaysOffByDefault() {
        XCTAssertFalse(ServerSettings.ngramEnabled(forModel: modelPath))
        let args = makeSettings().arguments
        XCTAssertFalse(args.contains("--spec-type"),
                       "no draft model and no opt-in: the engine must not get a speculation flag")
    }

    func testEnablingNgramAddsTheSpecType() {
        ServerSettings.setNgramEnabled(true, forModel: modelPath)
        XCTAssertTrue(ServerSettings.ngramEnabled(forModel: modelPath))
        let args = makeSettings().arguments
        guard let i = args.firstIndex(of: "--spec-type") else {
            return XCTFail("expected --spec-type in \(args)")
        }
        XCTAssertEqual(args[i + 1], "ngram-simple")
        // the measured sizes, not the engine defaults: see docs/benchmark-protocol.md
        XCTAssertEqual(args[args.firstIndex(of: "--spec-ngram-simple-size-n")! + 1], "16")
        XCTAssertEqual(args[args.firstIndex(of: "--spec-ngram-simple-size-m")! + 1], "16")
    }

    func testTheRouterPresetMirrorsTheArgument() {
        ServerSettings.setNgramEnabled(true, forModel: modelPath)
        let ini = makeSettings().routerPresetINI(modelPaths: [modelPath], ncmoeByPath: [:])
        XCTAssertTrue(ini.contains("spec-type = ngram-simple"),
                      "the router preset must show the same speculation the arguments send")
    }

    func testEnablingNgramRetiresMTPForTheModel() {
        NgramDecoder().setEnabled(true, forModel: modelPath)
        XCTAssertTrue(ServerSettings.ngramEnabled(forModel: modelPath))
        XCTAssertFalse(ServerSettings.mtpEnabled(forModel: modelPath),
                       "MTP wins the argument chain; leaving it on would make ngram do nothing")
        let args = makeSettings().arguments
        guard let i = args.firstIndex(of: "--spec-type") else {
            return XCTFail("expected --spec-type in \(args)")
        }
        XCTAssertEqual(args[i + 1], "ngram-simple")
    }

    func testEnablingMTPRetiresNgramForTheModel() {
        ServerSettings.setNgramEnabled(true, forModel: modelPath)
        MTPDecoder().setEnabled(true, forModel: modelPath)
        XCTAssertTrue(ServerSettings.mtpEnabled(forModel: modelPath))
        XCTAssertFalse(ServerSettings.ngramEnabled(forModel: modelPath),
                       "one --spec-type: turning MTP back on retires ngram")
    }

    func testTurningMTPOffLeavesNgramAlone() {
        ServerSettings.setNgramEnabled(true, forModel: modelPath)
        MTPDecoder().setEnabled(false, forModel: modelPath)
        XCTAssertTrue(ServerSettings.ngramEnabled(forModel: modelPath))
    }

    func testTheDecoderReportsItsState() {
        let decoder = NgramDecoder()
        XCTAssertTrue(decoder.isAvailable(forModel: modelPath), "ngram needs no files: every model can use it")
        XCTAssertFalse(decoder.isEnabled(forModel: modelPath))
        XCTAssertNil(decoder.draftPath(forModel: modelPath))
    }

    /// Every decoder stays in the manager's list so the settings UI can offer ngram
    /// beside the draft-based ones and on models that have neither.
    func testTheManagerOffersNgramBesideTheDraftDecoders() {
        let ids = SpeculativeDecoderManager.allDecoders.map(\.id)
        XCTAssertEqual(ids, ["mtp", "dflash", "ngram"])
    }
}
