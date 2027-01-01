// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ocompute",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "ocompute", targets: ["ocompute"]),
    ],
    targets: [
        .executableTarget(
            name: "ocompute",
            path: "Sources/ocompute"
        ),
    ]
)
