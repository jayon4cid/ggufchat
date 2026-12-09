import WidgetKit
import SwiftUI
import AppIntents
import ActivityKit

@main
struct BuddyWidgets: WidgetBundle {
    var body: some Widget {
        BuddyLiveActivity()
        TalkToBuddyControl()
    }
}

/// Buddy's "working" pill (the Android bubble): Lock Screen and Dynamic Island, with Stop.
struct BuddyLiveActivity: Widget {
    var body: some WidgetConfiguration {
        ActivityConfiguration(for: BuddyActivityAttributes.self) { context in
            LockScreenActivity(context: context)
                .widgetURL(URL(string: "buddy://chat?id=\(context.attributes.chatID)"))
        } dynamicIsland: { context in
            DynamicIsland {
                DynamicIslandExpandedRegion(.leading) {
                    Label(context.state.status, systemImage: context.state.needsYou ? "hand.raised.fill" : "sparkles")
                        .font(.caption).foregroundStyle(context.state.needsYou ? .orange : .primary)
                }
                DynamicIslandExpandedRegion(.trailing) {
                    Text(context.state.startedAt, style: .timer).font(.caption.monospacedDigit()).frame(maxWidth: 60)
                }
                DynamicIslandExpandedRegion(.center) {
                    Text(context.attributes.chatTitle).font(.caption.bold()).lineLimit(1)
                }
                DynamicIslandExpandedRegion(.bottom) {
                    HStack {
                        Text(context.state.step).font(.caption).lineLimit(2)
                        Spacer()
                        if context.state.status != "Done" {
                            Button(intent: StopTaskIntent(chatID: context.attributes.chatID)) { Image(systemName: "stop.fill") }
                                .tint(.red)
                        }
                    }
                }
            } compactLeading: {
                Image(systemName: context.state.needsYou ? "hand.raised.fill" : "sparkles")
                    .foregroundStyle(context.state.needsYou ? .orange : .accentColor)
            } compactTrailing: {
                Text(context.state.needsYou ? "You" : "…").font(.caption2)
            } minimal: {
                Image(systemName: context.state.needsYou ? "hand.raised.fill" : "sparkles")
            }
            .widgetURL(URL(string: "buddy://chat?id=\(context.attributes.chatID)"))
        }
    }
}

struct LockScreenActivity: View {
    let context: ActivityViewContext<BuddyActivityAttributes>
    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: context.state.needsYou ? "hand.raised.fill" : "sparkles")
                .font(.title2).foregroundStyle(context.state.needsYou ? .orange : .accentColor)
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(context.attributes.chatTitle).font(.headline).lineLimit(1)
                    Spacer()
                    if context.state.status != "Done" { Text(context.state.startedAt, style: .timer).font(.caption.monospacedDigit()) }
                }
                Text(context.state.step).font(.subheadline).lineLimit(2)
                Text(context.state.needsYou ? "Open Buddy or use the notification to answer" : context.state.status).font(.caption).foregroundStyle(.secondary)
            }
            if context.state.status != "Done" {
                Button(intent: StopTaskIntent(chatID: context.attributes.chatID)) { Image(systemName: "stop.fill") }
                    .tint(.red).accessibilityLabel("Stop")
            }
        }
        .padding()
    }
}

/// Control Center, Lock Screen and Action Button: talk to Buddy.
struct TalkToBuddyControl: ControlWidget {
    var body: some ControlWidgetConfiguration {
        StaticControlConfiguration(kind: "buddy.talk") {
            ControlWidgetButton(action: TalkToBuddyIntent()) {
                Label("Talk to Buddy", systemImage: "waveform")
            }
        }
        .displayName("Talk to Buddy")
        .description("Opens Buddy and starts listening.")
    }
}
