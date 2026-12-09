// swift-tools-version:6.0
// BuddyCore: everything in the iOS port that is not UI or an Apple-only framework.
// It builds and is tested on Linux too (swift test), so the agent loop, the
// providers, the approval rules and the parsers are checked without a Mac.
import PackageDescription

let package = Package(
    name: "BuddyCore",
    platforms: [.iOS(.v18), .macOS(.v15)],
    products: [
        .library(name: "BuddyCore", targets: ["BuddyCore"]),
    ],
    targets: [
        .target(name: "BuddyCore", swiftSettings: [.swiftLanguageMode(.v5)]),
        .testTarget(name: "BuddyCoreTests", dependencies: ["BuddyCore"], swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
