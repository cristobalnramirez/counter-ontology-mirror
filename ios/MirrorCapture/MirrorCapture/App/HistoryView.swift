import SwiftUI

struct HistoryView: View {
    @EnvironmentObject var store: RecordingStore
    @Environment(\.dismiss) var dismiss

    var body: some View {
        NavigationStack {
            List {
                if store.recordings.isEmpty {
                    ContentUnavailableView(
                        "No Recordings Yet",
                        systemImage: "video.slash",
                        description: Text("Recordings will appear here after you use Screen Recording with MirrorCapture selected.")
                    )
                } else {
                    ForEach(store.recordings) { recording in
                        RecordingRow(recording: recording)
                    }
                }
            }
            .navigationTitle("History")
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
            .onAppear { store.load() }
        }
    }
}

struct RecordingRow: View {
    let recording: Recording

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                Text(recording.filename)
                    .font(.subheadline.monospaced())
                    .lineLimit(1)
                Text(recording.createdAt, style: .relative)
                    .font(.caption)
                    .foregroundColor(.secondary)
            }

            Spacer()

            StatusBadge(status: recording.status)
        }
        .padding(.vertical, 4)
    }
}

struct StatusBadge: View {
    let status: Recording.Status

    var body: some View {
        Text(label)
            .font(.caption2.bold())
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(color.opacity(0.15))
            .foregroundColor(color)
            .cornerRadius(6)
    }

    private var label: String {
        switch status {
        case .pending:    return "PENDING"
        case .encrypting: return "ENCRYPTING"
        case .encrypted:  return "ENCRYPTED"
        case .uploading:  return "UPLOADING"
        case .uploaded:   return "UPLOADED"
        case .failed:     return "FAILED"
        }
    }

    private var color: Color {
        switch status {
        case .pending:    return .orange
        case .encrypting: return .blue
        case .encrypted:  return .purple
        case .uploading:  return .blue
        case .uploaded:   return .green
        case .failed:     return .red
        }
    }
}
