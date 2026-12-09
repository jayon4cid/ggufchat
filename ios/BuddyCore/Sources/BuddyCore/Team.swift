import Foundation

/// Members for a task: the chat's agent leads and hands parts to members, each an agent
/// of its own. Members can't ask the user questions; what they'd send comes to the user
/// as the leader's card; members that only look things up get no cards at all.
public enum TeamTools {
    public typealias RunMember = @Sendable (_ name: String, _ role: String, _ task: String, _ readOnly: Bool) async throws -> String

    public static func delegate(runMember: @escaping RunMember) -> any AgentTool {
        ClosureTool(
            name: "delegate",
            description: "Give independent parts of a task to team members who work at the same time. Each member gets its own task text (with everything it needs: it doesn't see this chat) and answers with a report. Members are read-only (look things up) unless works is true.",
            schema: Schema.object([
                "members": Schema.array(Schema.object([
                    "name": Schema.string("Short name, e.g. Researcher"),
                    "task": Schema.string("The member's whole task"),
                    "works": Schema.boolean("true if the member may change things (it still asks the user first)"),
                ], required: ["name", "task"]), "The members and their tasks"),
            ], required: ["members"]),
            group: "Team", risk: .readOnly,
            summary: { i in "Delegate to " + (i["members"]?.arrayValue ?? []).compactMap { $0["name"]?.stringValue }.joined(separator: ", ") }
        ) { input, ctx in
            guard !ctx.isRuleRun else { return .error("Teams aren't available in a message rule's run.") }
            let members = (input["members"]?.arrayValue ?? []).prefix(8)
            guard !members.isEmpty else { return .error("Give at least one member.") }
            let reports = await withTaskGroup(of: (Int, String).self) { g -> [String] in
                for (i, m) in members.enumerated() {
                    let name = m["name"]?.stringValue ?? "Member \(i + 1)"
                    let task = m["task"]?.stringValue ?? ""
                    let readOnly = !(m["works"]?.boolValue ?? false)
                    g.addTask {
                        do { return (i, "## \(name)\n" + (try await runMember(name, readOnly ? "looks things up" : "works", task, readOnly))) }
                        catch { return (i, "## \(name)\nFAILED: \(error.localizedDescription)") }
                    }
                }
                var out = Array(repeating: "", count: members.count)
                for await (i, r) in g { out[i] = r }
                return out
            }
            return ToolOutput(reports.joined(separator: "\n\n"))
        }
    }
}
