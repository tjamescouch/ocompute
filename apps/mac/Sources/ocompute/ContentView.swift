import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider().opacity(0.4)
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    dropWell
                    if !model.lastError.isEmpty {
                        errorCard
                    }
                    progressCard
                    devices
                    honesty
                }
                .padding(28)
            }
        }
        .background(Theme.page)
        .frame(minWidth: 860, minHeight: 640)
    }

    private var header: some View {
        HStack(alignment: .center, spacing: 12) {
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(Theme.blue)
                .frame(width: 28, height: 28)
                .overlay {
                    Image(systemName: "circle.hexagongrid.fill")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.white)
                }
            VStack(alignment: .leading, spacing: 1) {
                Text("ocompute")
                    .font(.system(size: 16, weight: .semibold))
                Text(model.status?.host.friendly ?? "This Mac")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.soft)
            }
            Spacer()
            statusPill
            Button("Open Job…") { model.openPanel() }
                .keyboardShortcut("o", modifiers: .command)
                .disabled(model.phase != .ready || model.busy)
        }
        .padding(.horizontal, 22)
        .padding(.vertical, 14)
        .background(.bar)
    }

    private var statusPill: some View {
        HStack(spacing: 7) {
            Circle()
                .fill(pillColor)
                .frame(width: 8, height: 8)
            Text(pillText)
                .font(.system(size: 12, weight: .medium))
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(Theme.card, in: Capsule())
        .overlay(Capsule().stroke(Theme.line, lineWidth: 1))
    }

    private var pillColor: Color {
        switch model.phase {
        case .starting: return Theme.amber
        case .failed: return Theme.red
        case .ready: return model.busy ? Theme.blue : Theme.green
        }
    }

    private var pillText: String {
        switch model.phase {
        case .starting: return "Starting"
        case .failed: return "Coordinator unavailable"
        case .ready: return model.busy ? "Computing" : "Ready"
        }
    }

    private var dropWell: some View {
        VStack(spacing: 14) {
            Image(systemName: model.dropTargeted ? "arrow.down.circle.fill" : "square.and.arrow.down")
                .font(.system(size: 36, weight: .regular))
                .foregroundStyle(model.dropTargeted ? Theme.blue : Theme.soft)
            Text(model.dropTargeted ? "Drop to compute" : "Drop a compute job")
                .font(.system(size: 26, weight: .semibold))
            Text("An ocompute job file: a program and its inputs. The cluster places the work. You never pick a machine.")
                .font(.system(size: 13))
                .foregroundStyle(Theme.soft)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 460)
            HStack(spacing: 10) {
                Button("Open Job…") { model.openPanel() }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.phase != .ready || model.busy)
                Menu("Sample Jobs") {
                    Button("Row energy") { model.submitSample("row-energy") }
                    Button("Field loop") { model.submitSample("field-loop") }
                    Button("Escape count") { model.submitSample("escape-count") }
                }
                .disabled(model.phase != .ready || model.busy)
            }
            .padding(.top, 4)
        }
        .frame(maxWidth: .infinity, minHeight: 250)
        .background(
            RoundedRectangle(cornerRadius: Theme.dropRadius, style: .continuous)
                .fill(model.dropTargeted ? Theme.blue.opacity(0.08) : Theme.card)
        )
        .overlay(
            RoundedRectangle(cornerRadius: Theme.dropRadius, style: .continuous)
                .strokeBorder(model.dropTargeted ? Theme.blue : Theme.line, style: StrokeStyle(lineWidth: model.dropTargeted ? 2 : 1, dash: model.dropTargeted ? [] : [7, 6]))
        )
        .onDrop(of: [.fileURL, .json], isTargeted: $model.dropTargeted, perform: model.handleDrop)
        .opacity(model.phase == .ready ? 1 : 0.55)
        .allowsHitTesting(model.phase == .ready)
    }

    private var errorCard: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(Theme.amber)
            Text(model.lastError)
                .font(.system(size: 13))
            Spacer()
        }
        .padding(16)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).stroke(Theme.line, lineWidth: 1))
    }

    @ViewBuilder
    private var progressCard: some View {
        if let job = model.job {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text(model.jobTitle.isEmpty ? "Current job" : model.jobTitle)
                        .font(.system(size: 15, weight: .semibold))
                    Spacer()
                    Text(job.state.capitalized)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(Theme.soft)
                }
                if let progress = job.progress {
                    ProgressView(value: progress)
                        .tint(Theme.blue)
                    Text(progressLabel(job))
                        .font(.system(size: 12).monospacedDigit())
                        .foregroundStyle(Theme.soft)
                } else if job.state == "running" {
                    ProgressView()
                        .controlSize(.small)
                    Text(job.note ?? "Running on one target.")
                        .font(.system(size: 12))
                        .foregroundStyle(Theme.soft)
                }
                if let lanes = job.lanes, !lanes.isEmpty {
                    HStack(spacing: 8) {
                        ForEach(lanes, id: \.name) { lane in
                            Text("\(lane.name) · \(lane.tiles) tiles")
                                .font(.system(size: 11, weight: .medium))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(lane.working ? Theme.blue.opacity(0.12) : Theme.page, in: Capsule())
                        }
                    }
                }
                if let result = model.result {
                    resultBlock(result)
                }
            }
            .padding(18)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).stroke(Theme.line, lineWidth: 1))
        }
    }

    private func progressLabel(_ job: JobStatus) -> String {
        if let done = job.done, let tiles = job.tiles {
            return "\(done) of \(tiles) tiles"
        }
        if let progress = job.progress {
            return "\(Int((progress * 100).rounded()))%"
        }
        return job.state
    }

    private func resultBlock(_ result: JobResult) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text(result.trust ?? "UNVERIFIED")
                    .font(.system(size: 12, weight: .semibold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background((result.trust == "AGREE" ? Theme.green : Theme.amber).opacity(0.15), in: Capsule())
                if let ran = result.ranOn {
                    Text(ran.map(\.machine).joined(separator: ", "))
                        .font(.system(size: 12))
                        .foregroundStyle(Theme.soft)
                }
            }
            if let output = result.outputs?.first {
                Text("\(output.dtype) \(output.shape.map(String.init).joined(separator: "×"))")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(Theme.soft)
            }
        }
        .padding(.top, 4)
    }

    private var devices: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Fabric")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(Theme.soft)
            if model.machines.isEmpty {
                Text(model.phase == .starting ? "Looking for machines…" : "No machines reported.")
                    .font(.system(size: 13))
                    .foregroundStyle(Theme.soft)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 230), spacing: 12)], spacing: 12) {
                    ForEach(model.machines) { machine in
                        DeviceCard(machine: machine)
                    }
                }
            }
        }
    }

    private var honesty: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(model.banner)
                .font(.system(size: 13, weight: .medium))
            ForEach(model.status?.notes ?? [], id: \.self) { note in
                Text(note)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.soft)
            }
            if case .failed(let why) = model.phase {
                Text(why)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.red)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous).stroke(Theme.line, lineWidth: 1))
    }
}

struct DeviceCard: View {
    var machine: Machine

    var body: some View {
        HStack(spacing: 12) {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(iconFill)
                .frame(width: 44, height: 44)
                .overlay {
                    Image(systemName: machine.symbol)
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(iconColor)
                }
            VStack(alignment: .leading, spacing: 3) {
                Text(machine.name)
                    .font(.system(size: 14, weight: .semibold))
                    .lineLimit(1)
                Text(machine.device.isEmpty ? (machine.why.isEmpty ? machine.kind : machine.why) : machine.device)
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.soft)
                    .lineLimit(2)
                HStack(spacing: 8) {
                    Text(machine.statusWord)
                    if let load = machine.load {
                        Text(String(format: "load %.2f", load))
                    }
                    if machine.tiles > 0 {
                        Text("\(machine.tiles) tiles")
                    }
                }
                .font(.system(size: 11).monospacedDigit())
                .foregroundStyle(Theme.soft)
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: Theme.cardRadius, style: .continuous)
                .stroke(machine.working ? Theme.blue.opacity(0.45) : Theme.line, lineWidth: 1)
        )
    }

    private var iconFill: Color {
        if machine.working { return Theme.blue.opacity(0.14) }
        if machine.available { return Theme.green.opacity(0.14) }
        return Theme.soft.opacity(0.10)
    }

    private var iconColor: Color {
        if machine.working { return Theme.blue }
        if machine.available { return Theme.green }
        return Theme.soft
    }
}
