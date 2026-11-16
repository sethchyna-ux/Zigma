// build.rs for zigma-core – generates gRPC bindings from protobuf
fn main() -> Result<(), Box<dyn std::error::Error>> {
    tonic_build::configure()
        .build_server(true)
        .build_client(true)
        .compile(&["../proto/zgeneration.proto"], &["../proto"])?;
    Ok(())
}
