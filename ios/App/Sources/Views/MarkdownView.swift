import SwiftUI
import BuddyCore

/// Answers in Markdown: headings, lists, code with a copy button, quotes, tables.
struct MarkdownView: View {
    let text: String
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(MarkdownParser.parse(text).enumerated()), id: \.offset) { _, b in block(b) }
        }
        .textSelection(.enabled)
    }

    private func inline(_ s: String) -> Text {
        if let a = try? AttributedString(markdown: s, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)) { return Text(a) }
        return Text(s)
    }

    @ViewBuilder private func block(_ b: MarkdownBlock) -> some View {
        switch b {
        case .heading(let level, let t):
            inline(t).font(level <= 1 ? .title2.bold() : level == 2 ? .title3.bold() : .headline)
        case .paragraph(let t):
            inline(t)
        case .bulletList(let items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, i in
                    HStack(alignment: .firstTextBaseline, spacing: 6) { Text("•"); inline(i) }
                }
            }
        case .numberedList(let start, let items):
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(items.enumerated()), id: \.offset) { n, i in
                    HStack(alignment: .firstTextBaseline, spacing: 6) { Text("\(start + n).").monospacedDigit(); inline(i) }
                }
            }
        case .code(let lang, let code):
            VStack(alignment: .leading, spacing: 0) {
                HStack {
                    Text(lang.isEmpty ? "code" : lang).font(.caption2).foregroundStyle(.secondary)
                    Spacer()
                    Button { UIPasteboard.general.string = code } label: { Image(systemName: "doc.on.doc").font(.caption) }
                        .accessibilityLabel("Copy code")
                }.padding(.horizontal, 10).padding(.top, 6)
                ScrollView(.horizontal) { Text(code).font(.system(.footnote, design: .monospaced)).padding(10) }
            }
            .background(.quaternary.opacity(0.5), in: .rect(cornerRadius: 10))
        case .quote(let t):
            HStack(spacing: 8) { Rectangle().fill(.secondary).frame(width: 3); inline(t).foregroundStyle(.secondary) }
        case .table(let header, let rows):
            ScrollView(.horizontal) {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 6) {
                    GridRow { ForEach(Array(header.enumerated()), id: \.offset) { _, h in inline(h).bold() } }
                    Divider()
                    ForEach(Array(rows.enumerated()), id: \.offset) { _, r in
                        GridRow { ForEach(Array(r.enumerated()), id: \.offset) { _, c in inline(c) } }
                    }
                }.padding(8)
            }
        case .rule:
            Divider()
        }
    }
}
