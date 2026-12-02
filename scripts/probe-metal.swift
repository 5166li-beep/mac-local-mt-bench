import Metal

func metalWorks() -> Bool {
    guard let device = MTLCreateSystemDefaultDevice(),
          let queue = device.makeCommandQueue(),
          let buffer = device.makeBuffer(length: 4, options: .storageModeShared),
          let command = queue.makeCommandBuffer(),
          let blit = command.makeBlitCommandEncoder()
    else { return false }

    blit.fill(buffer: buffer, range: 0..<buffer.length, value: 0xa5)
    blit.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    return command.status == .completed && buffer.contents().load(as: UInt8.self) == 0xa5
}

print(metalWorks() ? "metal=available" : "metal=unavailable")
