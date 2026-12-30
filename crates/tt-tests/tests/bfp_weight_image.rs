//! A stored BFP weight's packed tiles, read in tile order, are the same bytes however it is laid, and
//! uploaded again they are the same weight (what `tt_models::weight_cache` keeps on disk).
use tt_kernels::{
    bfp::{BfpFormat, BfpTensor},
    session::{Session, TileChoice},
};
use tt_ttsim::fork_scope;
#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn with_session(f: impl FnOnce(&mut Session<Transport<'_>>)) {
    if let Err(e) = fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(2),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(2),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// The weight's tiles in order, each its slot's bytes.
fn tiles(s: &mut Session<Transport<'_>>, t: &BfpTensor) -> Vec<u8> {
    let header = t.format().tile_image().header_bytes();
    let tiles = s.download_bfp_raw(t).unwrap();
    let slot = t.format().slot_bytes() as usize;
    assert!(
        tiles.iter().all(|t| t.len() == header + slot),
        "whole slots"
    );
    tiles.iter().flat_map(|t| t[header..].to_vec()).collect()
}

fn round_trip(s: &mut Session<Transport<'_>>, rows: usize, cols: usize, format: BfpFormat) {
    let values: Vec<f32> = (0..rows * cols).map(|i| ((i % 13) as f32) - 6.0).collect();
    let input = s.upload(&values, rows, cols).unwrap();
    // Laid by column, and interleaved: the file does not say which, and either comes back.
    let stored = s.store_bfp(&input, format).unwrap().as_bfp().unwrap();
    let rows_first = s.bfp_from_f32(&input, format).unwrap();
    let image = tiles(s, &stored);
    assert_eq!(
        image,
        tiles(s, &rows_first),
        "tile order, whatever the layout"
    );
    let restored = s.upload_bfp_tiles([rows, cols], format, &image).unwrap();
    let restored = restored.as_bfp().unwrap();
    assert_eq!(tiles(s, &restored), image);
    let decoded = s.download_bfp(&stored).unwrap();
    assert_eq!(s.download_bfp(&restored).unwrap(), decoded);
    // The check sees one changed datum.
    let mut wrong = image.clone();
    wrong[100] ^= 0x40;
    let wrong = s.upload_bfp_tiles([rows, cols], format, &wrong).unwrap();
    assert_ne!(s.download_bfp(&wrong.as_bfp().unwrap()).unwrap(), decoded);
    // Another shape's bytes are refused.
    let short = &image[..image.len() - 64];
    assert!(s.upload_bfp_tiles([rows, cols], format, short).is_err());
}

#[test]
fn a_weights_tiles_go_back_as_they_were_whatever_its_layout() {
    with_session(|s| {
        for format in [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2] {
            // Whole columns a channel, a narrow one, and a partial last tile.
            round_trip(s, 64, 256, format);
            round_trip(s, 128, 64, format);
            round_trip(s, 40, 300, format);
        }
    });
}
