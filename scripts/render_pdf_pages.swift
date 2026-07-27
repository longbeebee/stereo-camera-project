import AppKit
import Foundation
import PDFKit

guard CommandLine.arguments.count == 3 else {
    fputs("usage: render_pdf_pages.swift INPUT.pdf OUTPUT_DIR\n", stderr)
    exit(2)
}

let input = URL(fileURLWithPath: CommandLine.arguments[1])
let output = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

guard let document = PDFDocument(url: input) else {
    fputs("cannot open PDF\n", stderr)
    exit(1)
}

for index in 0..<document.pageCount {
    guard let page = document.page(at: index) else { continue }
    let bounds = page.bounds(for: .mediaBox)
    let scale: CGFloat = 2.0
    let pixelSize = NSSize(width: bounds.width * scale, height: bounds.height * scale)
    let image = NSImage(size: pixelSize)
    image.lockFocus()
    NSColor.white.setFill()
    NSRect(origin: .zero, size: pixelSize).fill()
    guard let context = NSGraphicsContext.current?.cgContext else { continue }
    context.saveGState()
    context.scaleBy(x: scale, y: scale)
    page.draw(with: .mediaBox, to: context)
    context.restoreGState()
    image.unlockFocus()

    guard let tiff = image.tiffRepresentation,
          let bitmap = NSBitmapImageRep(data: tiff),
          let png = bitmap.representation(using: .png, properties: [:]) else { continue }
    let target = output.appendingPathComponent(String(format: "page-%02d.png", index + 1))
    try png.write(to: target)
}

print("pages=\(document.pageCount)")
