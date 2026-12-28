use anyhow::{Result, ensure};
use std::sync::mpsc;
use wgpu::util::{BufferInitDescriptor, DeviceExt, DownloadBuffer};

const WORDS: [u32; 4] = [0x01234567, 0xfedcba98, 0xff010203, 0];

fn reference(word: u32, bits: u32) -> i32 {
    (0..32 / bits)
        .map(|lane| {
            let raw = (word >> (lane * bits)) & ((1 << bits) - 1);
            (raw as i32 - (1 << (bits - 1))) * (lane as i32 + 1)
        })
        .sum()
}

pub fn probe() -> Result<()> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
    let info = adapter.get_info();
    println!(
        "{} ({:?}, {:?}) {}",
        info.name, info.backend, info.device_type, info.driver_info
    );
    ensure!(
        matches!(
            info.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
        ),
        "Cannot confirm a hardware GPU on this adapter"
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let shader = device.create_shader_module(wgpu::include_wgsl!("probe.wgsl"));
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("packed dot product"),
        module: &shader,
        layout: None,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes: Vec<_> = WORDS.into_iter().flat_map(u32::to_le_bytes).collect();
    let input = device.create_buffer_init(&BufferInitDescriptor {
        label: Some("packed words"),
        contents: &bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Q4 and Q8 results"),
        size: input.size() * 2,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(WORDS.len() as u32, 2, 1);
    }
    queue.submit([encoder.finish()]);

    let (send, receive) = mpsc::channel();
    DownloadBuffer::read_buffer(&device, &queue, &output.slice(..), move |result| {
        let _ = send.send(result);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let data = receive.recv()??;
    for (row, bits) in [4, 8].into_iter().enumerate() {
        for (index, word) in WORDS.into_iter().enumerate() {
            let offset = (row * WORDS.len() + index) * 4;
            let actual = i32::from_le_bytes(data[offset..offset + 4].try_into()?);
            let expected = reference(word, bits);
            ensure!(
                actual == expected,
                "Q{bits} word {word:#x}: got {actual}, expected {expected}"
            );
        }
        println!(
            "Q{bits} matched CPU arithmetic on {} packed words",
            WORDS.len()
        );
    }
    Ok(())
}

#[test]
fn cpu_matches_known_results() {
    assert_eq!(WORDS.map(|w| reference(w, 4)), [-204, 168, -49, -288]);
    assert_eq!(WORDS.map(|w| reference(w, 8)), [-930, 920, -250, -1280]);
}
