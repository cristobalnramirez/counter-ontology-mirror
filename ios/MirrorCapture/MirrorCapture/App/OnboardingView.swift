import SwiftUI

struct OnboardingView: View {
    let onComplete: (Participant) -> Void

    @State private var nickname = ""

    var body: some View {
        VStack(spacing: 32) {
            Spacer()

            Image(systemName: "record.circle")
                .font(.system(size: 64))
                .foregroundColor(.red)

            Text("MirrorCapture")
                .font(.largeTitle.bold())

            Text("Screen recordings are encrypted on your device before upload. Only the researcher can decrypt them.")
                .font(.body)
                .multilineTextAlignment(.center)
                .foregroundColor(.secondary)
                .padding(.horizontal, 32)

            VStack(alignment: .leading, spacing: 8) {
                Text("Enter a nickname")
                    .font(.headline)
                TextField("e.g. alex", text: $nickname)
                    .textFieldStyle(.roundedBorder)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
            }
            .padding(.horizontal, 40)

            Button(action: submit) {
                Text("Get Started")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
                    .padding()
                    .background(nickname.isEmpty ? Color.gray : Color.blue)
                    .foregroundColor(.white)
                    .cornerRadius(12)
            }
            .disabled(nickname.isEmpty)
            .padding(.horizontal, 40)

            Spacer()
            Spacer()
        }
    }

    private func submit() {
        let trimmed = nickname.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let participant = Participant(nickname: trimmed)
        onComplete(participant)
    }
}
