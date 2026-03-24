import SwiftUI
import ReplayKit
import AVKit

struct ContentView: View {
    @EnvironmentObject var store: SessionStore
    @StateObject private var sessionManager = SessionManager()
    @StateObject private var transferManager = TransferManager()
    @State private var isTransferring = false

    var pendingCount: Int {
        store.sessions.filter {
            $0.transferStatus == .pending || $0.transferStatus == .failed
        }.count
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                // Recording status + broadcast picker
                recordingHeader
                    .padding(.vertical, 24)

                // Sync stall banner
                if transferManager.syncStalled, let stalled = transferManager.stalledSession {
                    syncStallBanner(session: stalled)
                }

                // Transfer button
                if pendingCount > 0 {
                    transferButton
                        .padding(.horizontal)
                        .padding(.bottom, 16)
                }

                // Session list
                sessionList
            }
            .background(Color(.systemBackground))
            .navigationTitle("Mirror")
            .onAppear {
                sessionManager.scanForNewSessions(store: store)
            }
            .onReceive(NotificationCenter.default.publisher(
                for: Notification.Name("com.mirror.lite.newRecording")
            )) { _ in
                sessionManager.scanForNewSessions(store: store)
            }
        }
        .preferredColorScheme(.dark)
    }

    // MARK: - Recording Header

    private var recordingHeader: some View {
        VStack(spacing: 16) {
            // System broadcast picker — this is how you start a broadcast.
            // Tapping it shows the system UI to select MirrorLite as the broadcast target.
            BroadcastPickerView()
                .frame(width: 80, height: 80)

            Text("Tap to start broadcast")
                .font(.subheadline)
                .foregroundColor(.secondary)
        }
    }

    // MARK: - Transfer Button

    private var transferButton: some View {
        Button(action: {
            isTransferring = true
            Task {
                await transferManager.transferAll(store: store)
                isTransferring = false
            }
        }) {
            HStack {
                if isTransferring {
                    ProgressView().tint(.white)
                }
                Text(isTransferring
                     ? "Transferring..."
                     : "Transfer to Mac (\(pendingCount))")
                    .font(.headline)
            }
            .frame(maxWidth: .infinity)
            .padding()
            .background(isTransferring ? Color.gray : Color.blue)
            .foregroundColor(.white)
            .cornerRadius(12)
        }
        .disabled(isTransferring)
    }

    // MARK: - Sync Stall Banner

    private func syncStallBanner(session: Session) -> some View {
        HStack {
            Image(systemName: "exclamationmark.icloud")
                .foregroundColor(.orange)
            Text("Recording not yet synced.")
                .font(.subheadline)
            Spacer()
            ShareLink(item: session.localURL) {
                Text("AirDrop")
                    .font(.subheadline.bold())
                    .foregroundColor(.blue)
            }
        }
        .padding()
        .background(Color(.systemGray6))
        .cornerRadius(8)
        .padding(.horizontal)
        .padding(.bottom, 8)
        .onTapGesture {
            transferManager.dismissStall()
        }
    }

    // MARK: - Session List

    private var sessionList: some View {
        List {
            ForEach(store.sessions) { session in
                SessionRow(session: session)
                    .swipeActions(edge: .trailing, allowsFullSwipe: true) {
                        Button(role: .destructive) {
                            sessionManager.deleteSession(session, store: store)
                        } label: {
                            Label("Delete", systemImage: "trash")
                        }
                    }
                    .swipeActions(edge: .leading) {
                        ShareLink(item: session.localURL) {
                            Label("Share", systemImage: "square.and.arrow.up")
                        }
                        .tint(.blue)
                    }
            }
        }
        .listStyle(.plain)
        .overlay {
            if store.sessions.isEmpty {
                ContentUnavailableView(
                    "No Sessions",
                    systemImage: "record.circle",
                    description: Text("Start a broadcast from Control Center to begin recording.")
                )
            }
        }
    }
}

// MARK: - Session Row

struct SessionRow: View {
    let session: Session

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text(session.createdAt, style: .date)
                    .font(.headline)
                HStack(spacing: 12) {
                    if let duration = session.duration {
                        Label(formatDuration(duration), systemImage: "clock")
                    }
                    if let size = session.fileSize {
                        Label(formatBytes(size), systemImage: "doc")
                    }
                }
                .font(.caption)
                .foregroundColor(.secondary)
            }

            Spacer()

            statusBadge
        }
        .padding(.vertical, 4)
    }

    @ViewBuilder
    private var statusBadge: some View {
        switch session.transferStatus {
        case .pending:
            Label("Pending", systemImage: "arrow.up.circle")
                .font(.caption)
                .foregroundColor(.secondary)
        case .transferring:
            ProgressView()
                .controlSize(.small)
        case .transferred:
            Image(systemName: "checkmark.icloud.fill")
                .foregroundColor(.green)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundColor(.orange)
        }
    }

    private func formatDuration(_ seconds: TimeInterval) -> String {
        let m = Int(seconds) / 60
        let s = Int(seconds) % 60
        return String(format: "%d:%02d", m, s)
    }

    private func formatBytes(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        return formatter.string(fromByteCount: bytes)
    }
}

// MARK: - Broadcast Picker (UIKit wrapper)

struct BroadcastPickerView: UIViewRepresentable {
    func makeUIView(context: Context) -> RPSystemBroadcastPickerView {
        let picker = RPSystemBroadcastPickerView(
            frame: CGRect(x: 0, y: 0, width: 80, height: 80)
        )
        // Filter to show only MirrorLite's broadcast extension
        picker.preferredExtension = Bundle.main.bundleIdentifier.map {
            $0.replacingOccurrences(of: ".MirrorLite", with: ".MirrorLite")
                + "Broadcast"
        }
        picker.showsMicrophoneButton = false

        // Style the button
        if let button = picker.subviews.first(where: { $0 is UIButton }) as? UIButton {
            button.setImage(
                UIImage(systemName: "record.circle",
                        withConfiguration: UIImage.SymbolConfiguration(pointSize: 48)),
                for: .normal
            )
            button.tintColor = .systemRed
        }

        return picker
    }

    func updateUIView(_ uiView: RPSystemBroadcastPickerView, context: Context) {}
}
