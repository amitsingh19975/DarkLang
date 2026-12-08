import AppKit
import SwiftUI

private struct JuliaContentView: View {
    let image: NSImage
    let title: String
    let subtitle: String

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.headline)
                        .foregroundStyle(.white)
                    Text(subtitle)
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.75))
                }
                Spacer()
                Text("Dark + SwiftUI")
                    .font(.caption.monospaced())
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(.white.opacity(0.14), in: Capsule())
                    .foregroundStyle(.white)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)
            .background(Color(red: 0.06, green: 0.07, blue: 0.13))

            Image(nsImage: image)
                .resizable()
                .aspectRatio(contentMode: .fit)
        }
        .background(Color.black)
    }
}

/// Presents a native macOS SwiftUI window displaying an RGBA8 pixel buffer rendered in Dark.
public func showJuliaWindow(
    _ title: String,
    _ subtitle: String,
    _ pixels: UnsafePointer<UInt8>,
    _ width: Int64,
    _ height: Int64
) {
    let w = Int(width)
    let h = Int(height)
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)

    guard let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil,
        pixelsWide: w,
        pixelsHigh: h,
        bitsPerSample: 8,
        samplesPerPixel: 4,
        hasAlpha: true,
        isPlanar: false,
        colorSpaceName: .calibratedRGB,
        bytesPerRow: w * 4,
        bitsPerPixel: 32
    ), let dst = rep.bitmapData else {
        return
    }
    memcpy(dst, pixels, w * h * 4)

    let nsImage = NSImage(size: NSSize(width: w, height: h))
    nsImage.addRepresentation(rep)

    let hosting = NSHostingView(
        rootView: JuliaContentView(image: nsImage, title: title, subtitle: subtitle)
    )
    let frame = NSRect(x: 0, y: 0, width: w, height: h + 52)
    let window = NSWindow(
        contentRect: frame,
        styleMask: [.titled, .closable, .miniaturizable, .resizable],
        backing: .buffered,
        defer: false
    )
    window.title = title
    window.contentView = hosting
    window.center()
    window.makeKeyAndOrderFront(nil)
    app.activate(ignoringOtherApps: true)
    app.run()
}
