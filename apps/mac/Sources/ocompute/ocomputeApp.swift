import AppKit
import SwiftUI

@main
struct OcomputeApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup("ocompute") {
            ContentView()
                .environmentObject(model)
                .onAppear { model.start() }
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                    model.stop()
                }
        }
        .defaultSize(width: 980, height: 720)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Job…") { model.openPanel() }
                    .keyboardShortcut("o", modifiers: .command)
            }
            CommandMenu("Compute") {
                Button("Row Energy") { model.submitSample("row-energy") }
                Button("Field Loop") { model.submitSample("field-loop") }
                Button("Escape Count") { model.submitSample("escape-count") }
            }
        }
    }
}
