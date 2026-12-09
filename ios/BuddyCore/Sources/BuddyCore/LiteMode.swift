import Foundation

/// Lite mode: a dozen tools at first, the rest in groups the agent loads when needed.
public enum LiteMode {
    public static let starterTools: Set<String> = ["confirm", "ask", "device_info", "open_url", "set_alarm", "start_timer",
                                                  "calendar_events", "notify", "schedule_message", "web_fetch", "run_shortcut", "clipboard_write"]
}
