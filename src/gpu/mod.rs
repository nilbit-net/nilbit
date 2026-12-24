//! Minimal `wgpu` device context for GPU inference.
//!
//! Selects a high-performance adapter (DX12 first on Windows, then any
//! available backend) and creates a device with storage limits raised for
//! packed multi-tensor buffers.

pub struct GpuContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_name: String,
    backend_name: String,
    features: wgpu::Features,
}

impl GpuContext {
    /// Optional device features actually enabled (probe with `Features::contains`).
    pub fn features(&self) -> wgpu::Features {
        self.features
    }

    /// Nanoseconds per timestamp tick (for timestamp-query profiling).
    pub fn timestamp_period(&self) -> f32 {
        self.queue.get_timestamp_period()
    }

    /// Initializes a high-performance GPU compute context, prioritizing `DX12` on Windows
    /// and falling back cleanly to any available backend (or `None` if no adapter exists).
    pub fn new() -> Option<Self> {
        pollster::block_on(Self::new_async())
    }

    async fn new_async() -> Option<Self> {
        let adapter = request_preferred_adapter().await?;
        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend_name = format!("{:?}", info.backend);

        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffers_per_shader_stage: adapter_limits
                .max_storage_buffers_per_shader_stage,
            ..wgpu::Limits::default()
        };

        // Timestamp queries are only used by profiling tools; request
        // them when the adapter offers them.
        let features = adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY
                | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("nilbit-gpu-device"),
                    required_features: features,
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .ok()?;

        Some(Self {
            device,
            queue,
            adapter_name,
            backend_name,
            features,
        })
    }

    /// Returns the selected GPU adapter name.
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns the active `wgpu` backend name (e.g., `Dx12`, `Vulkan`, `Metal`).
    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Returns a reference to the underlying `wgpu::Device`.
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns a reference to the underlying `wgpu::Queue`.
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }
}

pub(crate) async fn request_preferred_adapter() -> Option<wgpu::Adapter> {
    #[cfg(target_os = "windows")]
    {
        let dx12_instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12,
            ..Default::default()
        });
        if let Some(adapter) = dx12_instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
        {
            return Some(adapter);
        }
    }

    let fallback_instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    fallback_instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
}
