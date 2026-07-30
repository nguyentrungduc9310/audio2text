// a2t-record — system-audio capture and call detection for Audio2Text.
//
// macOS has no way to record what you hear from the command line: screencapture
// only exposes microphone input. CoreAudio process taps (14.2+) do the job
// without a virtual driver like BlackHole, so this helper wraps them.
//
//   a2t-record probe                    one JSON object of current call state
//   a2t-record devices                  the default input device, by name
//   a2t-record record --output FILE     tap the call app until SIGTERM
//
// Every line on stdout is JSON so the Python side never has to parse prose.

import Foundation
import CoreAudio
import AudioToolbox
import AVFoundation

// MARK: - CoreAudio selectors Swift does not surface

func fourCC(_ s: String) -> AudioObjectPropertySelector {
    var r: UInt32 = 0
    for c in s.utf8 { r = (r << 8) | UInt32(c) }
    return r
}

let selProcessList     = fourCC("prs#")
let selBundleID        = fourCC("pbid")
let selIsRunningInput  = fourCC("piri")
let selIsRunningOutput = fourCC("piro")

// Bundle IDs that mean "a call is happening". Teams and Zoom spread audio across
// helper processes, so these are prefixes rather than exact IDs.
//
// Browsers are included because Google Meet has no native app — but a browser
// holding the microphone is a weaker signal than Teams doing so, since any web
// page can do it. The 20-second threshold on the Python side is what keeps that
// from turning every voice message into a recorded meeting. Override the whole
// list with A2T_CALL_BUNDLES if that trade is wrong for you.
let defaultCallBundlePrefixes = [
    "com.microsoft.teams",
    "us.zoom",
    "com.google.Chrome",
    "com.microsoft.edgemac",
    "company.thebrowser.Browser",
]

let callBundlePrefixes: [String] = {
    guard let raw = ProcessInfo.processInfo.environment["A2T_CALL_BUNDLES"],
          !raw.trimmingCharacters(in: .whitespaces).isEmpty else {
        return defaultCallBundlePrefixes
    }
    return raw.split(separator: ",")
        .map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty }
}()

// MARK: - Output helpers

let stdoutLock = NSLock()

func emit(_ payload: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: payload),
          let line = String(data: data, encoding: .utf8) else { return }
    stdoutLock.lock()
    print(line)
    fflush(stdout)
    stdoutLock.unlock()
}

func emitError(_ message: String, code: String = "error") -> Never {
    emit(["event": "error", "code": code, "message": message])
    exit(1)
}

// MARK: - Process inspection

struct AudioProcess {
    let objectID: AudioObjectID
    let bundleID: String
    let usingMic: Bool
    let playingAudio: Bool
}

func boolProperty(_ obj: AudioObjectID, _ selector: AudioObjectPropertySelector) -> Bool {
    var addr = AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var value: UInt32 = 0
    var size = UInt32(MemoryLayout<UInt32>.size)
    guard AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, &value) == noErr else { return false }
    return value != 0
}

func stringProperty(_ obj: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
    var addr = AudioObjectPropertyAddress(
        mSelector: selector,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var cf: Unmanaged<CFString>?
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    let err = withUnsafeMutablePointer(to: &cf) { ptr -> OSStatus in
        AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, ptr)
    }
    guard err == noErr, let value = cf?.takeRetainedValue() else { return nil }
    return value as String
}

func audioProcesses() -> [AudioProcess] {
    var addr = AudioObjectPropertyAddress(
        mSelector: selProcessList,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var dataSize: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject),
                                         &addr, 0, nil, &dataSize) == noErr else { return [] }
    let count = Int(dataSize) / MemoryLayout<AudioObjectID>.size
    guard count > 0 else { return [] }
    var objects = [AudioObjectID](repeating: 0, count: count)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject),
                                     &addr, 0, nil, &dataSize, &objects) == noErr else { return [] }

    return objects.compactMap { obj in
        guard let bid = stringProperty(obj, selBundleID), !bid.isEmpty else { return nil }
        return AudioProcess(objectID: obj,
                            bundleID: bid,
                            usingMic: boolProperty(obj, selIsRunningInput),
                            playingAudio: boolProperty(obj, selIsRunningOutput))
    }
}

/// A call is in progress when a matching app holds the microphone open.
/// Playback alone is not enough — a notification chime would trigger it.
func callState() -> [String: Any] {
    let procs = audioProcesses()
    let matching = procs.filter { p in
        callBundlePrefixes.contains { p.bundleID.hasPrefix($0) }
    }
    let mic = matching.contains { $0.usingMic }
    let speaker = matching.contains { $0.playingAudio }
    return [
        "event": "state",
        "in_call": mic,
        "mic": mic,
        "speaker": speaker,
        "app_running": !matching.isEmpty,
        "matched_processes": matching.map { $0.bundleID },
    ]
}

// MARK: - Recording

func defaultOutputUID() -> String? {
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultOutputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var devID = AudioObjectID(0)
    var size = UInt32(MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject),
                                     &addr, 0, nil, &size, &devID) == noErr else { return nil }
    addr.mSelector = kAudioDevicePropertyDeviceUID
    return stringProperty(devID, kAudioDevicePropertyDeviceUID)
}

/// Fixed-capacity float ring buffer.
///
/// The IOProc runs on a realtime thread, where writing to a file would risk
/// dropouts on a long meeting. It only memcpy's into this buffer; a background
/// thread drains it to disk.
final class RingBuffer {
    private var storage: UnsafeMutablePointer<Float>
    private let capacity: Int
    private var readIndex = 0
    private var writeIndex = 0
    private var count = 0
    private let lock = NSLock()
    private(set) var overruns = 0

    init(capacity: Int) {
        self.capacity = capacity
        self.storage = UnsafeMutablePointer<Float>.allocate(capacity: capacity)
        self.storage.initialize(repeating: 0, count: capacity)
    }

    deinit {
        storage.deinitialize(count: capacity)
        storage.deallocate()
    }

    func write(_ src: UnsafePointer<Float>, _ n: Int) {
        lock.lock()
        defer { lock.unlock() }
        if capacity - count < n {
            // Drop the oldest audio rather than block the realtime thread.
            let drop = n - (capacity - count)
            readIndex = (readIndex + drop) % capacity
            count -= drop
            overruns += 1
        }
        for i in 0..<n {
            storage[(writeIndex + i) % capacity] = src[i]
        }
        writeIndex = (writeIndex + n) % capacity
        count += n
    }

    /// Returns up to `max` samples, or an empty array when the buffer is empty.
    func drain(max: Int) -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        let n = Swift.min(count, max)
        guard n > 0 else { return [] }
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            out[i] = storage[(readIndex + i) % capacity]
        }
        readIndex = (readIndex + n) % capacity
        count -= n
        return out
    }

    var pending: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }
}

final class Recorder {
    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var aggregateID = AudioObjectID(kAudioObjectUnknown)
    private var procID: AudioDeviceIOProcID?
    private var file: AVAudioFile?
    private var ring: RingBuffer!
    private var format: AVAudioFormat!        // what AVAudioFile wants written
    private var channels = 2
    private var scratch: UnsafeMutablePointer<Float>?
    private var scratchCapacity = 0
    private var writerThread: Thread?
    private var running = false
    private let outputURL: URL
    private let maxSeconds: Double
    private var framesWritten: Int64 = 0
    private var peak: Float = 0
    private let startedAt = Date()

    private let scope: String

    init(outputURL: URL, maxSeconds: Double, scope: String) {
        self.outputURL = outputURL
        self.maxSeconds = maxSeconds
        self.scope = scope
    }

    func start() {
        guard let outUID = defaultOutputUID() else {
            emitError("cannot resolve the default output device", code: "no_output_device")
        }

        // Tap the app that is actually on a call, not everything making noise.
        //
        // A global tap was the first choice, on the theory that narrowing it
        // risked missing audio from a process that spawned later. Recording a
        // real meeting proved the opposite risk larger: a browser playing a
        // video in another window drowned the meeting out completely, and the
        // transcript came back as somebody else's speech.
        //
        // Narrowing is safe here because recording starts *because* an app is
        // holding the microphone, so its processes already exist. Identify that
        // app by the prefix whose processes hold the mic, then tap every process
        // it owns — the one capturing the mic and the one playing the far side
        // are usually different helpers.
        let processes = audioProcesses()
        let inCallPrefixes = callBundlePrefixes.filter { prefix in
            processes.contains { $0.bundleID.hasPrefix(prefix) && $0.usingMic }
        }
        let callProcs = processes
            .filter { p in inCallPrefixes.contains { p.bundleID.hasPrefix($0) } }
            .map { $0.objectID }

        let useProcesses = (scope == "auto" && !callProcs.isEmpty)
            || (scope == "processes" && !callProcs.isEmpty)

        let description: CATapDescription
        if useProcesses {
            description = CATapDescription(stereoMixdownOfProcesses: callProcs)
        } else {
            description = CATapDescription(stereoGlobalTapButExcludeProcesses: [])
        }
        description.uuid = UUID()
        description.name = "Audio2Text meeting tap"
        description.muteBehavior = .unmuted   // the user must still hear the call
        description.isPrivate = true

        let tapErr = AudioHardwareCreateProcessTap(description, &tapID)
        guard tapErr == noErr else {
            emitError("AudioHardwareCreateProcessTap failed (\(tapErr)) — grant audio recording permission",
                      code: "tap_failed")
        }

        let aggregate: [String: Any] = [
            kAudioAggregateDeviceNameKey: "Audio2Text Capture",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceMainSubDeviceKey: outUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [],
            kAudioAggregateDeviceTapListKey: [[
                kAudioSubTapDriftCompensationKey: true,
                kAudioSubTapUIDKey: description.uuid.uuidString,
            ]],
        ]
        let aggErr = AudioHardwareCreateAggregateDevice(aggregate as CFDictionary, &aggregateID)
        guard aggErr == noErr else {
            emitError("AudioHardwareCreateAggregateDevice failed (\(aggErr))", code: "aggregate_failed")
        }

        var fmtAddr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var asbd = AudioStreamBasicDescription()
        var fsize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard AudioObjectGetPropertyData(tapID, &fmtAddr, 0, nil, &fsize, &asbd) == noErr else {
            emitError("cannot read the tap's stream format", code: "format_failed")
        }
        channels = Int(asbd.mChannelsPerFrame)

        // Whisper reads 16-bit PCM everywhere; float32 WAV trips up some tools.
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: asbd.mSampleRate,
            AVNumberOfChannelsKey: Int(asbd.mChannelsPerFrame),
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
        do {
            file = try AVAudioFile(forWriting: outputURL,
                                   settings: settings,
                                   commonFormat: .pcmFormatFloat32,
                                   interleaved: false)
        } catch {
            emitError("cannot open \(outputURL.path): \(error.localizedDescription)", code: "open_failed")
        }
        // Buffers handed to AVAudioFile must match its processing format exactly,
        // which is not necessarily the tap's layout.
        format = file!.processingFormat

        // 30 seconds of headroom between the audio thread and the disk.
        ring = RingBuffer(capacity: Int(asbd.mSampleRate) * channels * 30)

        // Interleaving on the audio thread must not allocate, so reserve room for
        // a generous callback up front.
        scratchCapacity = Int(asbd.mSampleRate) * channels
        scratch = UnsafeMutablePointer<Float>.allocate(capacity: scratchCapacity)

        let channelCount = channels
        let ioErr = AudioDeviceCreateIOProcIDWithBlock(&procID, aggregateID, nil) {
            [weak self] _, inInputData, _, _, _ in
            guard let self, self.running else { return }
            let bufferList = UnsafeMutableAudioBufferListPointer(
                UnsafeMutablePointer(mutating: inInputData))
            guard bufferList.count > 0 else { return }

            if bufferList.count == 1 {
                // Interleaved (or mono): already in the order the ring expects.
                let buffer = bufferList[0]
                guard let raw = buffer.mData else { return }
                let n = Int(buffer.mDataByteSize) / MemoryLayout<Float>.size
                self.ring.write(raw.assumingMemoryBound(to: Float.self), n)
            } else {
                // Planar: one buffer per channel, interleave before storing.
                guard let scratch = self.scratch else { return }
                let frames = Int(bufferList[0].mDataByteSize) / MemoryLayout<Float>.size
                let usable = Swift.min(frames, self.scratchCapacity / channelCount)
                guard usable > 0 else { return }
                for ch in 0..<Swift.min(channelCount, bufferList.count) {
                    guard let raw = bufferList[ch].mData else { continue }
                    let src = raw.assumingMemoryBound(to: Float.self)
                    for f in 0..<usable {
                        scratch[f * channelCount + ch] = src[f]
                    }
                }
                self.ring.write(scratch, usable * channelCount)
            }
        }
        guard ioErr == noErr, procID != nil else {
            emitError("AudioDeviceCreateIOProcIDWithBlock failed (\(ioErr))", code: "ioproc_failed")
        }

        running = true
        let writer = Thread { [weak self] in self?.drainLoop() }
        writer.name = "a2t-writer"
        writer.qualityOfService = .utility
        writer.start()
        writerThread = writer

        guard AudioDeviceStart(aggregateID, procID!) == noErr else {
            emitError("AudioDeviceStart failed", code: "start_failed")
        }

        emit([
            "event": "started",
            "output": outputURL.path,
            "sample_rate": asbd.mSampleRate,
            "channels": Int(asbd.mChannelsPerFrame),
            "scope": useProcesses ? "processes" : "global",
            "tapped_processes": useProcesses ? callProcs.count : 0,
        ])
    }

    private func drainLoop() {
        let chunk = 48000 * 2   // about a second of stereo
        var lastHeartbeat = Date()
        var warnedSilent = false

        while running || ring.pending > 0 {
            let samples = ring.drain(max: chunk)
            if samples.isEmpty {
                Thread.sleep(forTimeInterval: 0.1)
            } else {
                write(samples)
            }

            let elapsed = Date().timeIntervalSince(startedAt)

            // A tap that yields nothing looks exactly like a quiet meeting until
            // it is too late, so say so out loud while it can still be fixed.
            if !warnedSilent, elapsed > 45, peak < 0.001 {
                warnedSilent = true
                emit([
                    "event": "silence_warning",
                    "seconds": elapsed,
                    "message": "no audio captured in the first 45s — the tap may be pointed at the wrong processes",
                ])
            }

            if Date().timeIntervalSince(lastHeartbeat) >= 10 {
                lastHeartbeat = Date()
                emit([
                    "event": "level",
                    "seconds": format != nil ? Double(framesWritten) / format.sampleRate : 0,
                    "peak": peak,
                ])
            }

            if maxSeconds > 0, elapsed > maxSeconds {
                emit(["event": "max_duration_reached", "seconds": maxSeconds])
                stop()
                return
            }
        }
    }

    private func write(_ samples: [Float]) {
        guard let file, let format else { return }
        let channels = Int(format.channelCount)
        let frames = samples.count / channels
        guard frames > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: format,
                                            frameCapacity: AVAudioFrameCount(frames)) else { return }
        buffer.frameLength = AVAudioFrameCount(frames)
        guard let channelData = buffer.floatChannelData else { return }

        // The tap hands us interleaved samples; AVAudioPCMBuffer wants planar.
        var localPeak: Float = 0
        for frame in 0..<frames {
            for ch in 0..<channels {
                let value = samples[frame * channels + ch]
                channelData[ch][frame] = value
                localPeak = Swift.max(localPeak, abs(value))
            }
        }

        do {
            try file.write(from: buffer)
            framesWritten += Int64(frames)
            peak = Swift.max(peak, localPeak)
        } catch {
            emit(["event": "write_error", "message": error.localizedDescription])
        }
    }

    func stop() {
        guard running else { return }
        running = false

        if let procID {
            AudioDeviceStop(aggregateID, procID)
            AudioDeviceDestroyIOProcID(aggregateID, procID)
        }
        // Let the writer flush whatever the ring still holds.
        while ring.pending > 0 {
            let samples = ring.drain(max: 48000 * 2)
            if samples.isEmpty { break }
            write(samples)
        }

        if aggregateID != kAudioObjectUnknown { AudioHardwareDestroyAggregateDevice(aggregateID) }
        if tapID != kAudioObjectUnknown { AudioHardwareDestroyProcessTap(tapID) }
        scratch?.deallocate()
        scratch = nil

        file = nil   // closes the WAV and writes its header

        let seconds = format != nil ? Double(framesWritten) / format.sampleRate : 0
        emit([
            "event": "stopped",
            "output": outputURL.path,
            "seconds": seconds,
            "peak": peak,
            "silent": peak < 0.001,
            "overruns": ring?.overruns ?? 0,
        ])
        exit(0)
    }
}

// MARK: - Argument handling

// Signal sources stop firing once they are deallocated, so hold onto them.
var signalSources: [DispatchSourceSignal] = []

func argValue(_ name: String) -> String? {
    let args = CommandLine.arguments
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

let command = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "probe"

switch command {
case "probe":
    emit(callState())

case "devices":
    // ffmpeg addresses audio inputs by index, and those shift the moment an
    // iPhone or a headset appears. Report the default input by name so the
    // caller can resolve the index it happens to have right now.
    var addr = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultInputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var devID = AudioObjectID(0)
    var size = UInt32(MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject),
                                     &addr, 0, nil, &size, &devID) == noErr else {
        emitError("cannot read the default input device", code: "no_input_device")
    }
    let name = stringProperty(devID, kAudioObjectPropertyName)
        ?? stringProperty(devID, kAudioDevicePropertyDeviceNameCFString)
    emit([
        "event": "devices",
        "default_input": name ?? "",
        "default_output": defaultOutputUID() ?? "",
    ])

case "record":
    guard let output = argValue("--output") else {
        emitError("record requires --output FILE", code: "bad_args")
    }
    let maxSeconds = Double(argValue("--max-seconds") ?? "") ?? 14400   // 4 hours
    // auto: narrow to the app on a call when there is one, global otherwise.
    let scope = argValue("--scope") ?? "auto"
    guard ["auto", "global", "processes"].contains(scope) else {
        emitError("--scope must be auto, global or processes", code: "bad_args")
    }
    let recorder = Recorder(outputURL: URL(fileURLWithPath: output),
                            maxSeconds: maxSeconds,
                            scope: scope)

    for sig in [SIGTERM, SIGINT] {
        signal(sig, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
        source.setEventHandler { recorder.stop() }
        source.resume()
        // Keep the source alive for the process's lifetime.
        signalSources.append(source)
    }

    recorder.start()
    dispatchMain()

default:
    emitError("unknown command '\(command)' — expected probe, watch or record", code: "bad_args")
}
