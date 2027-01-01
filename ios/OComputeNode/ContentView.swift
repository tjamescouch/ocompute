import SwiftUI

struct ContentView: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    statusCard
                    capabilityCard
                    connectionCard
                    Toggle(isOn: Binding(
                        get: { model.enabled },
                        set: { model.setEnabled($0) }
                    )) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Lend this iPhone")
                                .font(.title2.weight(.semibold))
                            Text("Compute runs only while this switch is on and the app is in the foreground.")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    }
                    .toggleStyle(.switch)
                    .padding()
                    .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))

                    jobCard
                    selfTestCard
                }
                .padding()
            }
            .navigationTitle("ocompute")
        }
        .onChange(of: scenePhase) { _, phase in
            model.sceneChanged(phase)
        }
    }

    private var statusCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Status").font(.headline)
            Text(model.status)
            Text(model.canCompute ? "Foreground worker" : "Idle")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private var capabilityCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Device").font(.headline)
            labeled("GPU", model.capability.gpuName)
            labeled("Family", model.capability.gpuFamily)
            labeled("Memory", model.capability.memoryLabel)
            labeled("Metal working set", model.capability.metalMemoryLabel)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private var connectionCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Coordinator").font(.headline)
            Text("ocompute does not advertise Bonjour. Paste the address from `oc.browser_ring(host=\"0.0.0.0\")`, or type host, port and room.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            TextField("http://192.168.1.20:7117/#room=…", text: $model.pastedAddress)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .textFieldStyle(.roundedBorder)
            Button("Use pasted address") { model.applyPastedAddress() }
            TextField("Host", text: $model.host)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .textFieldStyle(.roundedBorder)
            TextField("Port", text: $model.port)
                .keyboardType(.numberPad)
                .textFieldStyle(.roundedBorder)
            SecureField("Room key", text: $model.room)
                .textFieldStyle(.roundedBorder)
        }
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private var jobCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Work").font(.headline)
            labeled("Current job", model.currentJob)
            labeled("Throughput", model.throughput)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private var selfTestCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Self-test").font(.headline)
            Text("Runs the Metal f32 matmul kernel against the CPU reference. No coordinator needed.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            Button("Run Metal vs CPU") { model.runSelfTest() }
                .buttonStyle(.borderedProminent)
            Text(model.lastSelfTest)
                .font(.footnote.monospaced())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding()
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))
    }

    private func labeled(_ name: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(name).foregroundStyle(.secondary)
            Spacer()
            Text(value).multilineTextAlignment(.trailing)
        }
        .font(.subheadline)
    }
}
