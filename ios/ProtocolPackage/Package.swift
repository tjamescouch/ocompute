// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "OComputeProtocol",
    platforms: [.macOS(.v13), .iOS(.v17)],
    products: [
        .library(name: "OComputeProtocol", targets: ["OComputeProtocol"]),
    ],
    targets: [
        .target(name: "OComputeProtocol"),
        .testTarget(
            name: "OComputeProtocolTests",
            dependencies: ["OComputeProtocol"]
        ),
    ]
)
