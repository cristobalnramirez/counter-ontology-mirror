import SwiftUI
import FirebaseCore

@main
struct MirrorCaptureApp: App {
    @StateObject private var store = RecordingStore()

    init() {
        FirebaseApp.configure()
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(store)
        }
    }
}

struct RootView: View {
    @State private var participant = Participant.load()

    var body: some View {
        if let p = participant {
            ContentView(participant: p)
        } else {
            OnboardingView { newParticipant in
                newParticipant.save()
                participant = newParticipant
            }
        }
    }
}
