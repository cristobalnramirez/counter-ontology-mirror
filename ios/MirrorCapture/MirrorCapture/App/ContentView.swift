import SwiftUI
import ReplayKit

struct ContentView: View {
    let participant: Participant
    @EnvironmentObject var store: RecordingStore
    @StateObject private var manager = RecordingManager()
    @State private var showHistory = false
    @State private var isProcessing = false

    var pendingCount: Int {
        store.recordings.filter { $0.status == .pending || $0.status == .encrypted }.count
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 24) {
                VStack(spacing: 12) {
                    Image(systemName: "checkmark.shield.fill")
                        .font(.system(size: 48))
                        .foregroundColor(.green)

                    Text("Ready to Record")
                        .font(.title2.bold())

                    Text("Participant: \(participant.nickname)")
                        .font(.subheadline)
                        .foregroundColor(.secondary)

                    Text("ID: \(participant.id)")
                        .font(.caption.monospaced())
                        .foregroundColor(.secondary)
                }
                .padding()

                VStack(alignment: .leading, spacing: 12) {
                    Label("How to Record", systemImage: "info.circle")
                        .font(.headline)

                    InstructionRow(step: 1, text: "Open Control Center (swipe down from top-right)")
                    InstructionRow(step: 2, text: "Long-press the Screen Recording button")
                    InstructionRow(step: 3, text: "Select \"MirrorCapture\" from the list")
                    InstructionRow(step: 4, text: "Tap Start Recording, then use Instagram/TikTok normally")
                    InstructionRow(step: 5, text: "When done, tap the red status bar and Stop")
                    InstructionRow(step: 6, text: "Come back here and tap \"Encrypt & Upload\"")
                }
                .padding()
                .background(Color(.systemGray6))
                .cornerRadius(12)
                .padding(.horizontal)

                if pendingCount > 0 {
                    Button(action: processRecordings) {
                        HStack {
                            if isProcessing {
                                ProgressView()
                                    .tint(.white)
                            }
                            Text(isProcessing ? "Processing..." : "Encrypt & Upload (\(pendingCount))")
                                .font(.headline)
                        }
                        .frame(maxWidth: .infinity)
                        .padding()
                        .background(isProcessing ? Color.gray : Color.blue)
                        .foregroundColor(.white)
                        .cornerRadius(12)
                    }
                    .disabled(isProcessing)
                    .padding(.horizontal)
                }

                Spacer()
            }
            .navigationTitle("MirrorCapture")
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button {
                        showHistory = true
                    } label: {
                        Image(systemName: "clock.arrow.circlepath")
                    }
                }
            }
            .sheet(isPresented: $showHistory) {
                HistoryView()
            }
            .onAppear {
                manager.scanForNewRecordings(store: store)
            }
        }
    }

    private func processRecordings() {
        isProcessing = true
        Task {
            await manager.processAll(store: store, participantId: participant.id)
            isProcessing = false
        }
    }
}

struct InstructionRow: View {
    let step: Int
    let text: String

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Text("\(step)")
                .font(.caption.bold())
                .frame(width: 24, height: 24)
                .background(Color.blue)
                .foregroundColor(.white)
                .clipShape(Circle())
            Text(text)
                .font(.subheadline)
        }
    }
}
