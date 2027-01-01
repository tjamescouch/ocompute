import SwiftUI

enum Theme {
    static let page = Color(nsColor: .windowBackgroundColor)
    static let card = Color(nsColor: .controlBackgroundColor)
    static let ink = Color.primary
    static let soft = Color.secondary
    static let line = Color.primary.opacity(0.08)
    static let blue = Color(red: 0.00, green: 0.478, blue: 1.00)
    static let green = Color(red: 0.20, green: 0.78, blue: 0.35)
    static let amber = Color(red: 1.00, green: 0.58, blue: 0.00)
    static let red = Color(red: 1.00, green: 0.23, blue: 0.19)

    static let cardRadius: CGFloat = 14
    static let dropRadius: CGFloat = 22
}
