// Рисует иконку gigaamx: swift macos/make_icon.swift <out.png>  (1024x1024, сетка macOS Big Sur+).
import AppKit
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

guard CommandLine.arguments.count == 2 else {
    FileHandle.standardError.write(Data("usage: make_icon.swift <out.png>\n".utf8))
    exit(2)
}

let size = 1024
let space = CGColorSpace(name: CGColorSpace.sRGB)!
guard let ctx = CGContext(
    data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0,
    space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
) else { exit(1) }

func color(_ hex: UInt32, _ alpha: CGFloat = 1) -> CGColor {
    CGColor(
        red: CGFloat((hex >> 16) & 0xFF) / 255,
        green: CGFloat((hex >> 8) & 0xFF) / 255,
        blue: CGFloat(hex & 0xFF) / 255,
        alpha: alpha
    )
}

// Тело иконки: 824x824 по центру, радиус ~185 (суперэллипс приближаем скруглённым прямоугольником).
let body = CGRect(x: 100, y: 100, width: 824, height: 824)
let radius: CGFloat = 185
let bodyPath = CGPath(roundedRect: body, cornerWidth: radius, cornerHeight: radius, transform: nil)

// Мягкая тень под телом.
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -14), blur: 28, color: color(0x000000, 0.28))
ctx.setFillColor(color(0x3B2CC9))
ctx.addPath(bodyPath)
ctx.fillPath()
ctx.restoreGState()

// Градиент сверху вниз: фиолетовый -> глубокий индиго.
ctx.saveGState()
ctx.addPath(bodyPath)
ctx.clip()
let gradient = CGGradient(
    colorsSpace: space,
    colors: [color(0x7C4DFF), color(0x3B2CC9)] as CFArray,
    locations: [0, 1]
)!
ctx.drawLinearGradient(gradient, start: CGPoint(x: 512, y: body.maxY), end: CGPoint(x: 512, y: body.minY), options: [])

// Лёгкий блик у верхней кромки.
let highlight = CGGradient(
    colorsSpace: space,
    colors: [color(0xFFFFFF, 0.20), color(0xFFFFFF, 0)] as CFArray,
    locations: [0, 1]
)!
ctx.drawLinearGradient(highlight, start: CGPoint(x: 512, y: body.maxY), end: CGPoint(x: 512, y: body.maxY - 340), options: [])
ctx.restoreGState()

// Тонкая внутренняя кромка.
ctx.saveGState()
ctx.addPath(bodyPath)
ctx.setStrokeColor(color(0xFFFFFF, 0.10))
ctx.setLineWidth(2)
ctx.strokePath()
ctx.restoreGState()

// Волна речи: 7 симметричных скруглённых столбиков.
let heights: [CGFloat] = [150, 270, 400, 500, 400, 270, 150]
let barWidth: CGFloat = 62
let gap: CGFloat = 38
let total = CGFloat(heights.count) * barWidth + CGFloat(heights.count - 1) * gap
var x = (CGFloat(size) - total) / 2
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -6), blur: 14, color: color(0x1B1070, 0.35))
ctx.setFillColor(color(0xFFFFFF))
for h in heights {
    let rect = CGRect(x: x, y: (CGFloat(size) - h) / 2, width: barWidth, height: h)
    ctx.addPath(CGPath(roundedRect: rect, cornerWidth: barWidth / 2, cornerHeight: barWidth / 2, transform: nil))
    ctx.fillPath()
    x += barWidth + gap
}
ctx.restoreGState()

guard let image = ctx.makeImage(),
      let dest = CGImageDestinationCreateWithURL(
        URL(fileURLWithPath: CommandLine.arguments[1]) as CFURL, UTType.png.identifier as CFString, 1, nil)
else { exit(1) }
CGImageDestinationAddImage(dest, image, nil)
guard CGImageDestinationFinalize(dest) else { exit(1) }
