use std::path::{Path, PathBuf};

use half::f16;
use crate::{
    build_mini_gemma4_assistant_gguf, build_mini_gemma4_moe_gguf, build_mini_inkling2_gguf,
    build_mini_qwen4_gguf,
    dequantize_row, dequantize_row_f8_e4m3, dequantize_row_iq2_xxs, dequantize_row_iq4_nl,
    dequantize_row_mxfp4, dequantize_row_nvfp4, dequantize_row_q2_k, dequantize_row_q3_k,
    dequantize_row_q4_0, dequantize_row_q4_1, dequantize_row_q4_k, dequantize_row_q5_0,
    dequantize_row_q6_k, dequantize_row_q8_0, dot_row_f32, f8_e4m3_to_fp32, format_gemma4_chat,
    format_gemma4_openai_chat, format_inkling2_chat, format_inkling2_chat_with_effort,
    format_qwen4_chat, format_qwen4_chat_with_options, format_qwen4_openai_chat, fp32_to_ue4m3,
    gpt2_byte_to_char, gpt2_bytes_to_unicode, gpt2_char_to_byte, gpt2_unicode_to_bytes,
    inkling2_effort_from_name, quantize_row, quantize_row_f8_e4m3, quantize_row_iq4_nl,
    quantize_row_nvfp4, split_inkling2_response, strip_inkling2_thinking, strip_qwen4_thinking,
    ue4m3_to_fp32_half, ChatFormatOptions, ChatMessage, ChatRole, ChatToolCall, ChatToolDef,
    GgmlType, GgufArray, GgufBuilder, GgufFile, GgufValue, LoopyPack, MiniGemma4AssistantSpec,
    MiniGemma4MoeSpec, MiniInkling2Spec, MiniQwen4Spec, OpenAiChatFormatOptions, PackedLayout,
    ReasoningEffort, RichChatMessage, Tokenizer, TokenizerKind, INKLING2_DEFAULT_REASONING_EFFORT,
    KVALUES_IQ4NL, LOOPY_PACK_PAGE_ALIGN,
};
use crate::iq_grids::{IQ2XXS_GRID, KSIGNS_IQ2XS};
use crate::tokenizer::{for_each_gpt4o_chunk, for_each_qwen4_chunk};

#[test]
fn test_q4_0_exact_nibble_order() {
    let d = f16::from_f32(2.0);
    let mut blk = Vec::with_capacity(18);
    blk.extend_from_slice(&d.to_le_bytes());
    for j in 0..16u8 {
        // Low nibble = j (maps to 0..15 -> j - 8), High nibble = 15 - j (maps to 16..31 -> 7 - j)
        blk.push(j | ((15 - j) << 4));
    }
    let mut out = vec![0.0f32; 32];
    dequantize_row_q4_0(&blk, &mut out).unwrap();
    for j in 0..16 {
        assert_eq!(out[j], ((j as i32 - 8) as f32) * 2.0);
        assert_eq!(out[j + 16], ((7 - j as i32) as f32) * 2.0);
    }
}

#[test]
fn test_q8_0_exact() {
    let d = f16::from_f32(0.5);
    let mut blk = Vec::with_capacity(34);
    blk.extend_from_slice(&d.to_le_bytes());
    for j in 0..32i8 {
        blk.push((j - 16) as u8);
    }
    let mut out = vec![0.0f32; 32];
    dequantize_row_q8_0(&blk, &mut out).unwrap();
    for (j, &val) in out.iter().enumerate() {
        assert_eq!(val, ((j as i32 - 16) as f32) * 0.5);
    }
}

#[test]
fn test_q2_k_and_q3_k_exact_against_ggml_reference() {
    // Q2_K block: scales[16], qs[64], d=1.0, dmin=0.5
    let mut blk2 = Vec::with_capacity(84);
    for i in 0..16u8 {
        blk2.push((i + 1) | (((i % 3) + 1) << 4));
    }
    for i in 0..64u32 {
        blk2.push(((i * 17) & 0xFF) as u8);
    }
    blk2.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
    blk2.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());

    let mut out2 = vec![0.0f32; 256];
    dequantize_row_q2_k(&blk2, &mut out2).unwrap();
    assert_eq!(out2[0], -0.5);
    assert_eq!(out2[1], 0.5);
    assert_eq!(out2[16], -1.0);
    assert_eq!(out2[32], -1.5);
    assert_eq!(out2[64], -1.0);
    assert_eq!(out2[96], -0.5);
    assert_eq!(out2[128], -1.5);
    assert_eq!(out2[255], -0.5);

    let x_exact: Vec<f32> = (0..256i32).map(|i| ((i % 7) - 3) as f32).collect();
    let ref_exact2: f32 = out2.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
    let fast_exact2 = dot_row_f32(GgmlType::Q2_K, &blk2, &x_exact).unwrap();
    assert_eq!(ref_exact2, fast_exact2);

    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 100.0) * 0.03).collect();
    let ref_dot2: f32 = out2.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let fast_dot2 = dot_row_f32(GgmlType::Q2_K, &blk2, &x).unwrap();
    assert!(
        (ref_dot2 - fast_dot2).abs() < 1e-3,
        "Q2_K dot mismatch: ref={ref_dot2}, fast={fast_dot2}"
    );

    // Q3_K block: hmask[32], qs[64], scales[12], d=1.0
    let mut blk3 = Vec::with_capacity(110);
    for i in 0..32u8 {
        blk3.push(if i % 2 == 0 { 0xAA } else { 0x55 });
    }
    for i in 0..64u32 {
        blk3.push(((i * 29) & 0xFF) as u8);
    }
    for i in 0..12u8 {
        blk3.push(33 + i);
    }
    blk3.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());

    let mut out3 = vec![0.0f32; 256];
    dequantize_row_q3_k(&blk3, &mut out3).unwrap();
    assert_eq!(out3[0], 60.0);
    assert_eq!(out3[1], -15.0);
    assert_eq!(out3[16], -8.0);
    assert_eq!(out3[32], 0.0);
    assert_eq!(out3[64], -20.0);
    assert_eq!(out3[96], 0.0);
    assert_eq!(out3[128], -8.0);
    assert_eq!(out3[255], 120.0);

    let ref_exact3: f32 = out3.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
    let fast_exact3 = dot_row_f32(GgmlType::Q3_K, &blk3, &x_exact).unwrap();
    assert_eq!(ref_exact3, fast_exact3);

    let ref_dot3: f32 = out3.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let fast_dot3 = dot_row_f32(GgmlType::Q3_K, &blk3, &x).unwrap();
    assert!(
        (ref_dot3 - fast_dot3).abs() < 1e-3,
        "Q3_K dot mismatch: ref={ref_dot3}, fast={fast_dot3}"
    );
}

#[test]
fn test_q6_k_exact_against_ggml_reference() {
    let mut blk = vec![0u8; 210];
    // ql[0]=0x21, ql[32]=0x43, qh[0]=0xE4, scales[0..16]=1..16, d=1.0
    blk[0] = 0x21;
    blk[32] = 0x43;
    blk[128] = 0xE4;
    for s in 0..16 {
        blk[192 + s] = (s + 1) as u8;
    }
    blk[208..210].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());

    let mut out = vec![0.0f32; 256];
    dequantize_row_q6_k(&blk, &mut out).unwrap();
    assert_eq!(out[0], -31.0);
    assert_eq!(out[32], -39.0);
    assert_eq!(out[64], 10.0);
    assert_eq!(out[96], 140.0);
    assert_eq!(out[16], -64.0);
    assert_eq!(out[48], -128.0);
    assert_eq!(out[80], -192.0);
    assert_eq!(out[112], -256.0);
    assert_eq!(out[128], -288.0);
}

#[test]
fn test_q4_k_exact_against_ggml_reference() {
    let mut blk = vec![0u8; 144];
    blk[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
    blk[2..4].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
    let scales = [1u8, 2, 3, 4, 1, 1, 1, 1, 0x55, 0x66, 0x77, 0x88];
    blk[4..16].copy_from_slice(&scales);
    blk[16] = 0x21; // qs[0]
    blk[16 + 32] = 0x43; // qs[32]

    let mut out = vec![0.0f32; 256];
    dequantize_row_q4_k(&blk, &mut out).unwrap();
    assert_eq!(out[0], 0.5);
    assert_eq!(out[32], 3.5);
    assert_eq!(out[64], 8.5);
    assert_eq!(out[96], 15.5);
    assert_eq!(out[128], -2.5);
    assert_eq!(out[160], -3.0);
}

#[test]
fn test_mxfp4_exact_against_ggml_reference() {
    let mut blk = vec![0u8; 17];
    blk[0] = 127; // E8M0 scale = 1.0 (half = 0.5 applied to doubled kvalues)
    for j in 0..16u8 {
        blk[1 + j as usize] = j | ((15 - j) << 4);
    }
    let mut out = vec![0.0f32; 32];
    dequantize_row_mxfp4(&blk, &mut out).unwrap();
    let expected = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0,
    ];
    assert_eq!(out.as_slice(), &expected);

    // Check e=0 and e=128
    let mut blk2 = vec![0u8; 17];
    blk2[0] = 128;
    blk2[1] = 0x21;
    dequantize_row_mxfp4(&blk2, &mut out).unwrap();
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], 0.0);
    assert_eq!(out[16], 2.0);
}

#[test]
fn test_ue4m3_and_f8_e4m3_codes() {
    // UE4M3 scale: 4 exponent bits (bias 7), 3 mantissa bits, result halved.
    assert_eq!(ue4m3_to_fp32_half(0x00), 0.0);
    assert_eq!(ue4m3_to_fp32_half(0x7F), 0.0);
    assert_eq!(ue4m3_to_fp32_half(0x38), 0.5); // 1.0
    assert_eq!(ue4m3_to_fp32_half(0x3C), 0.75); // 1.5
    assert_eq!(ue4m3_to_fp32_half(0x40), 1.0); // 2.0
    assert_eq!(ue4m3_to_fp32_half(0x7E), 224.0); // 448, the largest scale
    assert_eq!(ue4m3_to_fp32_half(0x08), 1.0 / 128.0); // smallest normal, 2^-6
    assert_eq!(ue4m3_to_fp32_half(0x01), 1.0 / 1024.0); // subnormal 1 * 2^-9
    assert_eq!(ue4m3_to_fp32_half(0x07), 7.0 / 1024.0); // subnormal 7 * 2^-9
    assert_eq!(ue4m3_to_fp32_half(0xB8), 0.5); // bit 7 is ignored

    // Encoder: exact codes, round half up into the next exponent, clamps and subnormals.
    assert_eq!(fp32_to_ue4m3(0.0), 0);
    assert_eq!(fp32_to_ue4m3(-1.0), 0);
    assert_eq!(fp32_to_ue4m3(f32::NAN), 0);
    assert_eq!(fp32_to_ue4m3(1.0), 0x38);
    assert_eq!(fp32_to_ue4m3(1.5), 0x3C);
    assert_eq!(fp32_to_ue4m3(1.0625), 0x39);
    assert_eq!(fp32_to_ue4m3(1.9375), 0x40);
    assert_eq!(fp32_to_ue4m3(448.0), 0x7E);
    assert_eq!(fp32_to_ue4m3(1.0e6), 0x7E);
    assert_eq!(fp32_to_ue4m3(3.0 / 512.0), 0x03);
    assert_eq!(fp32_to_ue4m3(1.0 / 128.0), 0x04);
    assert_eq!(fp32_to_ue4m3(1.0e-6), 0);
    for code in 1u8..0x78 {
        let v = 2.0 * ue4m3_to_fp32_half(code);
        assert_eq!(fp32_to_ue4m3(v), code, "code {code:#x}");
    }
    for code in 0x78u8..0x7F {
        assert_eq!(fp32_to_ue4m3(2.0 * ue4m3_to_fp32_half(code)), 0x7E, "code {code:#x}");
    }

    // F8_E4M3 element: sign bit, same exponent and mantissa layout, no halving.
    assert_eq!(f8_e4m3_to_fp32(0x00), 0.0);
    assert!(f8_e4m3_to_fp32(0x80) == 0.0 && f8_e4m3_to_fp32(0x80).is_sign_negative());
    assert_eq!(f8_e4m3_to_fp32(0x38), 1.0);
    assert_eq!(f8_e4m3_to_fp32(0xB8), -1.0);
    assert_eq!(f8_e4m3_to_fp32(0x3C), 1.5);
    assert_eq!(f8_e4m3_to_fp32(0x40), 2.0);
    assert_eq!(f8_e4m3_to_fp32(0x01), 1.0 / 512.0);
    assert_eq!(f8_e4m3_to_fp32(0x87), -7.0 / 512.0);
    assert_eq!(f8_e4m3_to_fp32(0x08), 1.0 / 64.0);
    assert_eq!(f8_e4m3_to_fp32(0x7E), 448.0);
    assert_eq!(f8_e4m3_to_fp32(0xFE), -448.0);
    assert!(f8_e4m3_to_fp32(0x7F).is_nan());
    assert!(f8_e4m3_to_fp32(0xFF).is_nan());

    let vals = [1.0f32, -1.5, 448.0, 0.0, -1.0 / 512.0, 2.0, -448.0, 7.0 / 512.0];
    let q = quantize_row_f8_e4m3(&vals);
    assert_eq!(q, vec![0x38, 0xBC, 0x7E, 0x00, 0x81, 0x40, 0xFE, 0x07]);
    let mut dq = vec![0.0f32; vals.len()];
    dequantize_row_f8_e4m3(&q, &mut dq).unwrap();
    assert_eq!(dq.as_slice(), &vals);
    let x: Vec<f32> = (0..vals.len()).map(|i| 0.25 * i as f32 - 1.0).collect();
    let want: f32 = vals.iter().zip(&x).map(|(a, b)| a * b).sum();
    assert_eq!(dot_row_f32(GgmlType::F8_E4M3, &q, &x).unwrap(), want);
}

#[test]
fn test_nvfp4_exact_against_ggml_reference() {
    assert_eq!(GgmlType::NVFP4.block_size(), 64);
    assert_eq!(GgmlType::NVFP4.type_size(), 36);
    let mut blk = vec![0u8; 36];
    blk[0] = 0x38;
    blk[1] = 0x40;
    blk[2] = 0x3C;
    blk[3] = 0x00;
    for j in 0..8u8 {
        blk[4 + j as usize] = j | ((15 - j) << 4);
        blk[12 + j as usize] = (8 + j) | ((7 - j) << 4);
        blk[20 + j as usize] = 0x7F;
        blk[28 + j as usize] = 0x77;
    }
    let mut out = vec![1.0f32; 64];
    dequantize_row_nvfp4(&blk, &mut out).unwrap();
    #[rustfmt::skip]
    let expected: [f32; 64] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
        0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
        12.0, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0, 0.0,
        -9.0, -9.0, -9.0, -9.0, -9.0, -9.0, -9.0, -9.0,
        9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_eq!(out.as_slice(), &expected);

    let mut out2 = vec![0.0f32; 64];
    dequantize_row(GgmlType::NVFP4, &blk, &mut out2).unwrap();
    assert_eq!(out2, out);

    let q = quantize_row_nvfp4(&expected).unwrap();
    assert_eq!(q.len(), 36);
    assert_eq!(&q[..4], &[0x38, 0x40, 0x3C, 0x00]);
    let mut back = vec![0.0f32; 64];
    dequantize_row_nvfp4(&q, &mut back).unwrap();
    assert_eq!(back.as_slice(), &expected);

    assert!(dequantize_row_nvfp4(&blk[..35], &mut out).is_err());
    assert!(dequantize_row_nvfp4(&blk, &mut out[..32]).is_err());
    assert!(quantize_row_nvfp4(&expected[..48]).is_err());
}

#[test]
fn test_nvfp4_roundtrip_and_dot_row_f32() {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.013).collect();
    let w: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();

    let q = quantize_row(GgmlType::NVFP4, &w).unwrap();
    assert_eq!(q.len(), 4 * 36);
    let mut dq = vec![0.0f32; 256];
    dequantize_row(GgmlType::NVFP4, &q, &mut dq).unwrap();

    for (s, (wb, db)) in w.chunks(16).zip(dq.chunks(16)).enumerate() {
        let amax = wb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (a, b) in wb.iter().zip(db) {
            assert!((a - b).abs() <= amax * 0.2, "sub-block {s}: {a} vs {b}, amax {amax}");
        }
    }

    let ref_dot: f32 = dq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    let fast_dot = dot_row_f32(GgmlType::NVFP4, &q, &x).unwrap();
    assert!(
        (ref_dot - fast_dot).abs() < 1e-4,
        "NVFP4 dot mismatch: ref={ref_dot} fast={fast_dot}"
    );

    let q2 = quantize_row(GgmlType::NVFP4, &dq).unwrap();
    let mut dq2 = vec![0.0f32; 256];
    dequantize_row(GgmlType::NVFP4, &q2, &mut dq2).unwrap();
    assert_eq!(dq2, dq);
}

#[test]
fn test_iq2_xxs_and_iq4_nl_exact_and_dot_row_f32() {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 120.0) * 0.017).collect();

    // IQ4_NL exact layout: d = 0.5, nibbles j and 15 - j
    assert_eq!(GgmlType::IQ4_NL.block_size(), 32);
    assert_eq!(GgmlType::IQ4_NL.type_size(), 18);
    let mut iq4_blk = Vec::with_capacity(18);
    iq4_blk.extend_from_slice(&f16::from_f32(0.5).to_le_bytes());
    for j in 0..16u8 {
        iq4_blk.push(j | ((15 - j) << 4));
    }
    let mut iq4_out = vec![0.0f32; 32];
    dequantize_row_iq4_nl(&iq4_blk, &mut iq4_out).unwrap();
    for j in 0..16 {
        assert_eq!(iq4_out[j], 0.5 * KVALUES_IQ4NL[j] as f32);
        assert_eq!(iq4_out[j + 16], 0.5 * KVALUES_IQ4NL[15 - j] as f32);
    }
    let iq4_w: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.23).sin() * 2.0).collect();
    let iq4_q = quantize_row_iq4_nl(&iq4_w).unwrap();
    let mut iq4_dq = vec![0.0f32; 256];
    dequantize_row(GgmlType::IQ4_NL, &iq4_q, &mut iq4_dq).unwrap();
    let want_iq4: f32 = iq4_dq.iter().zip(&x).map(|(a, b)| a * b).sum();
    let got_iq4 = dot_row_f32(GgmlType::IQ4_NL, &iq4_q, &x).unwrap();
    assert!((want_iq4 - got_iq4).abs() < 1e-4, "IQ4_NL dot {want_iq4} vs {got_iq4}");

    // IQ2_XXS exact layout: 66 bytes / 256 elements
    assert_eq!(GgmlType::IQ2_XXS.block_size(), 256);
    assert_eq!(GgmlType::IQ2_XXS.type_size(), 66);
    let mut xx_blk = vec![0u8; 66];
    xx_blk[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
    for ib32 in 0..8usize {
        for l in 0..4usize {
            xx_blk[2 + ib32 * 8 + l] = ((ib32 * 29 + l * 13) & 0xFF) as u8;
        }
        let aux1 = ((ib32 as u32 & 15) << 28)
            | ((ib32 as u32 * 17) & 127)
            | (((ib32 as u32 * 31 + 5) & 127) << 7)
            | (((ib32 as u32 * 43 + 11) & 127) << 14)
            | (((ib32 as u32 * 59 + 19) & 127) << 21);
        xx_blk[2 + ib32 * 8 + 4..2 + ib32 * 8 + 8].copy_from_slice(&aux1.to_le_bytes());
    }
    let mut xx_out = vec![0.0f32; 256];
    dequantize_row_iq2_xxs(&xx_blk, &mut xx_out).unwrap();
    // Verify group 0, sub-group 0 against IQ2XXS_GRID and KSIGNS_IQ2XS
    let db0 = 0.25f32 * (0.5 + 0.0) * 0.25f32;
    let grid0 = IQ2XXS_GRID[0].to_le_bytes();
    let signs0 = KSIGNS_IQ2XS[0];
    for j in 0..8 {
        let expect = db0 * grid0[j] as f32 * if signs0 & (1 << j) != 0 { -1.0 } else { 1.0 };
        assert_eq!(xx_out[j], expect);
    }
    let want_xx: f32 = xx_out.iter().zip(&x).map(|(a, b)| a * b).sum();
    let got_xx = dot_row_f32(GgmlType::IQ2_XXS, &xx_blk, &x).unwrap();
    assert!((want_xx - got_xx).abs() < 1e-5, "IQ2_XXS dot {want_xx} vs {got_xx}");
}

#[test]
fn test_quant_roundtrip_and_dot_row_f32() {
    let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.013).collect();
    let w: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.17).sin() * 1.5).collect();

    for ty in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q6_K,
        GgmlType::MXFP4,
    ] {
        let q = quantize_row(ty, &w).unwrap();
        let mut dq = vec![0.0f32; 256];
        dequantize_row(ty, &q, &mut dq).unwrap();

        let ref_dot: f32 = dq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fast_dot = dot_row_f32(ty, &q, &x).unwrap();
        assert!(
            (ref_dot - fast_dot).abs() < 1e-4,
            "dot mismatch for {ty:?}: ref={ref_dot} fast={fast_dot}"
        );
    }
}

#[test]
fn test_gguf_metadata_types_and_mmap() {
    let mut b = GgufBuilder::new()
        .kv_u32("test.u32", 42)
        .kv_i32("test.i32", -7)
        .kv_f32("test.f32", 3.25)
        .kv_bool("test.bool", true)
        .kv_str("test.str", "hello")
        .kv_array("test.arr_bool", GgufArray::Bool(vec![true, false, true]))
        .kv_array("test.arr_i32", GgufArray::I32(vec![8, 8, 2]))
        .kv_array("test.arr_str", GgufArray::String(vec!["a".into(), "b".into()]));
    b.add_f32_tensor("vec", &[4], &[1.0, 2.0, 3.0, 4.0]);
    let bytes = b.build();

    let path = std::env::temp_dir().join(format!("loopy_gguf_test_{}.gguf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let gguf = GgufFile::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(gguf.version(), 3);
    assert_eq!(gguf.get_u32("test.u32"), Some(42));
    assert_eq!(gguf.get_i32("test.i32"), Some(-7));
    assert_eq!(gguf.get_f32("test.f32"), Some(3.25));
    assert_eq!(gguf.get_bool("test.bool"), Some(true));
    assert_eq!(gguf.get_str("test.str"), Some("hello"));
    assert_eq!(
        gguf.get_metadata("test.arr_bool")
            .and_then(GgufValue::as_bool_vec),
        Some(vec![true, false, true])
    );
    assert_eq!(
        gguf.get_metadata("test.arr_i32")
            .and_then(GgufValue::as_i32_vec),
        Some(vec![8, 8, 2])
    );
    assert_eq!(gguf.dequantize_tensor("vec").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(gguf.gguf_data_slice().len(), 16);
}

#[test]
fn test_synthetic_moe_and_assistant_gguf_roundtrip() {
    let moe_spec = MiniGemma4MoeSpec::default();
    let moe_bytes = build_mini_gemma4_moe_gguf(&moe_spec);
    let moe_gguf = GgufFile::from_bytes(moe_bytes).unwrap();
    assert_eq!(moe_gguf.get_str("general.architecture"), Some("gemma4"));
    assert_eq!(moe_gguf.get_u32("gemma4.block_count"), Some(2));
    assert!(moe_gguf.tensor("blk.0.attn_v.weight").is_some());
    assert!(moe_gguf.tensor("blk.1.attn_v.weight").is_none()); // k_eq_v on full layer
    assert_eq!(
        moe_gguf.require_tensor("token_embd.weight").unwrap().ggml_type,
        GgmlType::Q6_K
    );

    let asst_spec = MiniGemma4AssistantSpec::for_main(&moe_spec);
    let asst_bytes = build_mini_gemma4_assistant_gguf(&asst_spec);
    let asst_gguf = GgufFile::from_bytes(asst_bytes).unwrap();
    assert_eq!(
        asst_gguf.get_str("general.architecture"),
        Some("gemma4-assistant")
    );
    assert_eq!(
        asst_gguf.get_u32("gemma4-assistant.embedding_length_out"),
        Some(256)
    );
    assert!(asst_gguf.tensor("nextn.pre_projection.weight").is_some());
    assert!(asst_gguf.tensor("nextn.post_projection.weight").is_some());

    let tok = Tokenizer::from_gguf(&moe_gguf).unwrap();
    assert_eq!(tok.bos_token_id(), 2);
    assert_eq!(tok.eos_token_id(), 1);
    assert!(tok.is_stop_token(1));
    assert!(tok.is_stop_token(106));

    let formatted = format_gemma4_chat(
        &[ChatMessage::user("hello")],
        ChatFormatOptions::default(),
    );
    assert_eq!(
        formatted,
        "<|turn>user\nhello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
    let ids = tok.encode(&formatted, true).unwrap();
    assert_eq!(ids[0], 2);
    assert_eq!(ids[1], 105);
    assert!(ids.contains(&106));
}

fn cached_gemma4_mtp_path() -> Option<PathBuf> {
    let base = ["LOOPY_MODELS_DIR", "LOOPY_MODEL_DIR"]
        .into_iter()
        .find_map(std::env::var_os)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|h| PathBuf::from(h).join(".cache").join("loopy").join("models"))
        })?;
    [
        base.join("MTP").join("mtp-gemma-4-26B-A4B-it-Q8_0.gguf"),
        base.join("mtp-gemma-4-26B-A4B-it-Q8_0.gguf"),
    ]
    .into_iter()
    .find(|p| p.exists())
}

#[test]
fn test_real_gemma4_tokenizer_and_bench_prompts_if_present() {
    let Some(mtp_path) = cached_gemma4_mtp_path() else {
        return;
    };
    let prompts_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/prompts.json");
    if !prompts_path.exists() {
        return;
    }
    let gguf = GgufFile::open(&mtp_path).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tok.vocab_size(), 262_144);
    assert_eq!(tok.bos_token_id(), 2);
    assert_eq!(tok.eos_token_id(), 1);
    assert_eq!(tok.turn_end_id(), Some(106));
    assert!(tok.is_stop_token(106));

    // Exact reference token IDs posted by @bench-baseline for `short_qa`
    let short_raw = "Explain why virtual memory uses multi-level page tables instead of a flat array, covering TLB hits and 4-level translation.";
    assert_eq!(
        tok.encode(short_raw, false).unwrap(),
        vec![
            155122, 3217, 9144, 6571, 6178, 5074, 236772, 5909, 3104, 11740, 5205, 529, 496,
            6648, 3499, 236764, 14086, 34147, 236799, 16737, 532, 236743, 236812, 236772, 5909,
            13959, 236761
        ]
    );

    let formatted = format_gemma4_chat(
        &[ChatMessage::user(short_raw)],
        ChatFormatOptions::default(),
    );
    assert_eq!(
        tok.encode(&formatted, true).unwrap(),
        vec![
            2, 105, 2364, 107, 155122, 3217, 9144, 6571, 6178, 5074, 236772, 5909, 3104, 11740,
            5205, 529, 496, 6648, 3499, 236764, 14086, 34147, 236799, 16737, 532, 236743, 236812,
            236772, 5909, 13959, 236761, 106, 107, 105, 4368, 107, 100, 45518, 107, 101
        ]
    );

    // Verify all 4 prompts in bench/prompts.json match expected lengths & chat template formatting
    let json_text = std::fs::read_to_string(prompts_path).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json_text).unwrap();
    for p in v["prompts"].as_array().unwrap() {
        let prompt = p["prompt"].as_str().unwrap();
        let expected_formatted = p["formatted_prompt"].as_str().unwrap();
        let expected_len = p["expected_prompt_tokens"].as_u64().unwrap() as usize;
        let mine_fmt = format_gemma4_chat(
            &[ChatMessage::user(prompt)],
            ChatFormatOptions::default(),
        );
        assert_eq!(mine_fmt, expected_formatted, "chat template mismatch for {}", p["id"]);
        let encoded = tok.encode(&mine_fmt, true).unwrap();
        assert_eq!(encoded.len(), expected_len, "token count mismatch for {}", p["id"]);
    }

    // Verify round-trip decode on ASCII + unicode + emojis + byte fallback
    let sample = "Hello, world!\n  foo\t🚀 café \u{00a0} 1234";
    let ids = tok.encode(sample, false).unwrap();
    let dec = tok.decode(&ids, true).unwrap();
    assert_eq!(dec, sample);

    // Verify incremental TokenStreamDecoder buffers partial UTF-8 bytes cleanly
    let rocket_ids = tok.encode("🚀", false).unwrap();
    let mut stream = tok.stream_decoder(true);
    let mut collected = String::new();
    for id in rocket_ids {
        collected.push_str(&stream.push(id));
    }
    collected.push_str(&stream.finish());
    assert_eq!(collected, "🚀");

    // Verify multi-turn Gemma 4 chat template strips thinking from prior model turns
    let conv = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("Hi"),
        ChatMessage::assistant("<|channel>thought\nsecret<channel|>Hello!"),
        ChatMessage::user("Next"),
    ];
    let formatted_conv = format_gemma4_chat(&conv, ChatFormatOptions::default());
    assert_eq!(
        formatted_conv,
        "<|turn>system\nBe concise.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello!<turn|>\n<|turn>user\nNext<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
}

#[test]
fn test_loopy_pack_v1_bit_exact_roundtrip_and_mmap_cache() {
    let spec = MiniGemma4MoeSpec::default();
    let gguf_bytes = build_mini_gemma4_moe_gguf(&spec);
    let gguf = GgufFile::from_bytes(gguf_bytes).unwrap();

    let pack_path =
        std::env::temp_dir().join(format!("loopy_pack_test_{}.lpack", std::process::id()));
    let _ = std::fs::remove_file(&pack_path);

    let (pack, used_path, built1) = LoopyPack::open_or_build(&gguf, Some(&pack_path)).unwrap();
    assert!(built1);
    assert_eq!(used_path, pack_path);

    // Second open_or_build must hit existing cache without rebuilding
    let (pack2, _, built2) = LoopyPack::open_or_build(&gguf, Some(&pack_path)).unwrap();
    assert!(!built2);
    assert_eq!(pack2.source_fingerprint(), pack.source_fingerprint());
    let _ = std::fs::remove_file(&pack_path);

    // 16 KiB file offset alignment and OS-page-aligned mmap data pointer (16 KiB on macOS, 4 KiB on Linux)
    assert_eq!(pack.data_offset() % LOOPY_PACK_PAGE_ALIGN, 0);
    let os_page_align = if cfg!(target_os = "macos") {
        LOOPY_PACK_PAGE_ALIGN
    } else {
        4096
    };
    assert_eq!(pack.data_ptr() as usize % os_page_align, 0);
    for e in pack.entries() {
        assert_eq!(e.layout.base_offset() % 16, 0, "unaligned entry {}", e.name);
    }

    // Bit-exact Q6_K token_embd equivalence
    let raw_embd = gguf.dequantize_tensor("token_embd.weight").unwrap();
    let packed_embd = pack.dequantize_entry_to_f32("token_embd.weight").unwrap();
    assert_eq!(raw_embd, packed_embd);

    // Bit-exact LoopyQ4_0 equivalence on dense/attn matrices
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_output.weight",
    ] {
        assert!(matches!(
            pack.entry(name).unwrap().layout,
            PackedLayout::LoopyQ4_0 { .. }
        ));
        let raw = gguf.dequantize_tensor(name).unwrap();
        let packed = pack.dequantize_entry_to_f32(name).unwrap();
        assert_eq!(raw, packed, "bit-exact mismatch on {name}");
    }

    // Router F32 -> F16 equivalence
    for layer in 0..2 {
        let rname = format!("blk.{layer}.ffn_gate_inp.weight");
        assert!(matches!(
            pack.entry(&rname).unwrap().layout,
            PackedLayout::RouterF16 { .. }
        ));
        let raw = gguf.dequantize_tensor(&rname).unwrap();
        let packed = pack.dequantize_entry_to_f32(&rname).unwrap();
        assert_eq!(raw.len(), packed.len());
        for (a, b) in raw.iter().zip(packed.iter()) {
            assert_eq!(f16::from_f32(*a).to_f32(), *b);
        }
    }

    // Bit-exact LoopyMoeQ4_0 expert slab equivalence
    let d = spec.hidden_size;
    let moe_ff = spec.expert_feed_forward_length;
    for layer in 0..2 {
        assert!(pack.moe_entry(layer).is_some());
        let raw_gu = gguf
            .dequantize_tensor(&format!("blk.{layer}.ffn_gate_up_exps.weight"))
            .unwrap();
        let raw_down = gguf
            .dequantize_tensor(&format!("blk.{layer}.ffn_down_exps.weight"))
            .unwrap();
        for exp in 0..spec.n_experts {
            let (g, u, dn) = pack.dequantize_moe_expert(layer, exp).unwrap();
            let gu_base = exp * (d * 2 * moe_ff);
            assert_eq!(g.as_slice(), &raw_gu[gu_base..gu_base + d * moe_ff]);
            assert_eq!(
                u.as_slice(),
                &raw_gu[gu_base + d * moe_ff..gu_base + 2 * d * moe_ff]
            );
            let dn_base = exp * (moe_ff * d);
            assert_eq!(dn.as_slice(), &raw_down[dn_base..dn_base + moe_ff * d]);
        }
    }
}

#[test]
fn test_q5_0_and_q4_1_exact_against_ggml_reference() {
    // Q5_0: 22 bytes / 32 elems = f16 d + u32 qh + u8 qs[16]
    let d5 = f16::from_f32(0.25);
    // Alternate high bits across low half (bits 0..16) and high half (bits 16..32)
    let qh: u32 = 0xA5A5_5A5A;
    let mut blk5 = Vec::with_capacity(22);
    blk5.extend_from_slice(&d5.to_le_bytes());
    blk5.extend_from_slice(&qh.to_le_bytes());
    for j in 0..16u8 {
        blk5.push(j | ((15 - j) << 4));
    }
    let mut out5 = vec![0.0f32; 32];
    dequantize_row_q5_0(&blk5, &mut out5).unwrap();
    for j in 0..16usize {
        let hi0 = ((qh >> j) & 1) << 4;
        let hi1 = ((qh >> (j + 16)) & 1) << 4;
        let q0 = ((j as u32) | hi0) as i32 - 16;
        let q1 = (((15 - j) as u32) | hi1) as i32 - 16;
        assert_eq!(out5[j], (q0 as f32) * 0.25);
        assert_eq!(out5[j + 16], (q1 as f32) * 0.25);
    }
    let x_exact: Vec<f32> = (0..32i32).map(|i| ((i % 7) - 3) as f32).collect();
    let ref_dot5: f32 = out5.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
    let fast_dot5 = dot_row_f32(GgmlType::Q5_0, &blk5, &x_exact).unwrap();
    assert_eq!(ref_dot5, fast_dot5);

    // Q4_1: 20 bytes / 32 elems = f16 d + f16 m + u8 qs[16]
    let d41 = f16::from_f32(0.5);
    let m41 = f16::from_f32(-3.25);
    let mut blk41 = Vec::with_capacity(20);
    blk41.extend_from_slice(&d41.to_le_bytes());
    blk41.extend_from_slice(&m41.to_le_bytes());
    for j in 0..16u8 {
        blk41.push(j | ((15 - j) << 4));
    }
    let mut out41 = vec![0.0f32; 32];
    dequantize_row_q4_1(&blk41, &mut out41).unwrap();
    for j in 0..16usize {
        assert_eq!(out41[j], (j as f32) * 0.5 - 3.25);
        assert_eq!(out41[j + 16], ((15 - j) as f32) * 0.5 - 3.25);
    }
    let ref_dot41: f32 = out41.iter().zip(x_exact.iter()).map(|(a, b)| a * b).sum();
    let fast_dot41 = dot_row_f32(GgmlType::Q4_1, &blk41, &x_exact).unwrap();
    assert_eq!(ref_dot41, fast_dot41);

    // Verify is_supported_cpu_dequant
    assert!(GgmlType::Q5_0.is_supported_cpu_dequant());
    assert!(GgmlType::Q4_1.is_supported_cpu_dequant());
}

#[test]
fn test_gpt2_byte_unicode_bijection() {
    assert_eq!(gpt2_byte_to_char(0x00), '\u{0100}');
    assert_eq!(gpt2_byte_to_char(b'\n'), 'Ċ');
    assert_eq!(gpt2_byte_to_char(b' '), 'Ġ');
    assert_eq!(gpt2_byte_to_char(b'!'), '!');
    assert_eq!(gpt2_byte_to_char(b'~'), '~');
    assert_eq!(gpt2_byte_to_char(0x7F), '\u{0121}');
    assert_eq!(gpt2_byte_to_char(0xA0), '\u{0142}');
    assert_eq!(gpt2_byte_to_char(0xAD), '\u{0143}');
    assert_eq!(gpt2_byte_to_char(0xFF), 'ÿ');

    let all_bytes: Vec<u8> = (0u8..=255u8).collect();
    let encoded = gpt2_bytes_to_unicode(&all_bytes);
    assert_eq!(encoded.chars().count(), 256);
    let decoded = gpt2_unicode_to_bytes(&encoded);
    assert_eq!(decoded, all_bytes);

    for b in 0u8..=255u8 {
        let ch = gpt2_byte_to_char(b);
        assert_eq!(gpt2_char_to_byte(ch), Some(b));
    }
    assert_eq!(gpt2_char_to_byte(' '), None);
    assert_eq!(gpt2_char_to_byte('\u{0144}'), None);
}

#[test]
fn test_qwen4_pretokenizer_chunks() {
    let split = |s: &str| -> Vec<String> {
        let mut out = Vec::new();
        for_each_qwen4_chunk(s, |c| out.push(c.to_string()));
        out
    };

    assert_eq!(
        split("don't I've we'LL he'D IT'S they'RE I'm"),
        vec![
            "don", "'t", " I", "'ve", " we", "'LL", " he", "'D", " IT", "'S", " they", "'RE",
            " I", "'m"
        ]
    );
    assert_eq!(
        split("hello, world!\n"),
        vec!["hello", ",", " world", "!\n"]
    );
    assert_eq!(split("1234"), vec!["1", "2", "3", "4"]);
    assert_eq!(split("   123"), vec!["  ", " ", "1", "2", "3"]);
    assert_eq!(split("   \n\n  foo"), vec!["   \n\n", " ", " foo"]);
    assert_eq!(split("foo  "), vec!["foo", "  "]);
    assert_eq!(split("a + b"), vec!["a", " +", " b"]);
    assert_eq!(split("a++b"), vec!["a", "++", "b"]);
    assert_eq!(split("  .foo"), vec![" ", " .", "foo"]);
    assert_eq!(split("\t.foo"), vec!["\t", ".foo"]);
    assert_eq!(
        split("café e\u{0301} 你好42"),
        vec!["café", " e\u{0301}", " 你好", "4", "2"]
    );
}

#[test]
fn test_gpt2_bpe_ignore_merges_specials_and_streaming() {
    // Build a minimal GPT-2 BPE vocab where "Ġdirect" is in vocab WITHOUT any merge rule creating it.
    // With pre="qwen4", ignore_merges=true MUST emit its single token ID directly.
    // With pre="default", ignore_merges=false MUST fall back to byte/merge encoding.
    let mut tokens = Vec::new();
    let mut ttypes = Vec::new();
    for b in 0u8..=255u8 {
        tokens.push(gpt2_byte_to_char(b).to_string());
        ttypes.push(1i32);
    }
    let pad_id = tokens.len() as u32;
    tokens.push("<|endoftext|>".to_string());
    ttypes.push(3);
    let im_start_id = tokens.len() as u32;
    tokens.push("<|im_start|>".to_string());
    ttypes.push(3);
    let eos_id = tokens.len() as u32;
    tokens.push("<|im_end|>".to_string());
    ttypes.push(3);
    let short_sp_id = tokens.len() as u32;
    tokens.push("<|sp|>".to_string());
    ttypes.push(4);
    let long_sp_id = tokens.len() as u32;
    tokens.push("<|sp|>long".to_string());
    ttypes.push(4);
    let direct_id = tokens.len() as u32;
    tokens.push("Ġdirect".to_string());
    ttypes.push(1);
    let merged_hi_id = tokens.len() as u32;
    tokens.push("hi".to_string());
    ttypes.push(1);

    let build_tok = |pre: &str| {
        let bytes = GgufBuilder::new()
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_str("tokenizer.ggml.pre", pre)
            .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens.clone()))
            .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes.clone()))
            .kv_array(
                "tokenizer.ggml.merges",
                GgufArray::String(vec!["h i".to_string()]),
            )
            .kv_u32("tokenizer.ggml.eos_token_id", eos_id)
            .kv_u32("tokenizer.ggml.padding_token_id", pad_id)
            .kv_bool("tokenizer.ggml.add_bos_token", false)
            .build();
        let gguf = GgufFile::from_bytes(bytes).unwrap();
        Tokenizer::from_gguf(&gguf).unwrap()
    };

    let tok_qwen4 = build_tok("qwen4");
    assert_eq!(tok_qwen4.kind(), TokenizerKind::Gpt2Bpe);
    assert!(tok_qwen4.ignore_merges());
    assert!(!tok_qwen4.add_bos_token());
    assert!(tok_qwen4.is_stop_token(eos_id));
    assert!(tok_qwen4.is_stop_token(pad_id));
    assert!(tok_qwen4.is_eog_token(eos_id));
    assert!(tok_qwen4.is_eog_token(pad_id));

    // ignore_merges=true emits direct_id for " direct" even with no merge rule
    let ids = tok_qwen4.encode("hi direct", false).unwrap();
    assert_eq!(ids, vec![merged_hi_id, direct_id]);
    assert_eq!(tok_qwen4.decode(&ids, true).unwrap(), "hi direct");

    // ignore_merges=false does NOT short-circuit " direct"
    let tok_default = build_tok("default");
    assert!(!tok_default.ignore_merges());
    let ids_default = tok_default.encode("hi direct", false).unwrap();
    assert_eq!(ids_default[0], merged_hi_id);
    assert_eq!(ids_default.len(), 1 + 7); // "hi" + 7 raw bytes for " direct"
    assert_eq!(tok_default.decode(&ids_default, true).unwrap(), "hi direct");

    // Longest-first special token matching
    let sp_ids = tok_qwen4
        .encode("<|im_start|><|sp|>long<|sp|><|im_end|>", false)
        .unwrap();
    assert_eq!(sp_ids, vec![im_start_id, long_sp_id, short_sp_id, eos_id]);
    assert_eq!(tok_qwen4.decode(&sp_ids, true).unwrap(), "");
    assert_eq!(
        tok_qwen4.decode(&sp_ids, false).unwrap(),
        "<|im_start|><|sp|>long<|sp|><|im_end|>"
    );

    // Lossless streaming UTF-8 decode across split multi-byte emoji + CJK tokens
    let utf8_sample = "Hello 🚀 你好 café!\n";
    let utf8_ids = tok_qwen4.encode(utf8_sample, false).unwrap();
    assert_eq!(tok_qwen4.decode(&utf8_ids, true).unwrap(), utf8_sample);
    let mut stream = tok_qwen4.stream_decoder(true);
    let mut streamed = String::new();
    for id in utf8_ids {
        streamed.push_str(&stream.push(id));
    }
    streamed.push_str(&stream.finish());
    assert_eq!(streamed, utf8_sample);
}

#[test]
fn test_qwen4_chat_template_and_strip_thinking() {
    let msgs = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("What is 2+2?"),
        ChatMessage::assistant("<think>2+2=4</think>4"),
        ChatMessage::user("And 3+3?"),
    ];

    let no_think = format_qwen4_chat(&msgs, false);
    assert_eq!(
        no_think,
        "<|im_start|>system\nBe concise.<|im_end|>\n\
         <|im_start|>user\nWhat is 2+2?<|im_end|>\n\
         <|im_start|>assistant\n<think>2+2=4</think>4<|im_end|>\n\
         <|im_start|>user\nAnd 3+3?<|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    );

    let with_think = format_qwen4_chat(&msgs, true);
    assert!(with_think.ends_with("<|im_start|>assistant\n<think>"));

    let no_gen = format_qwen4_chat_with_options(
        &[ChatMessage::user("Hi")],
        ChatFormatOptions {
            add_generation_prompt: false,
            enable_thinking: false,
            include_bos_token: false,
        },
    );
    assert_eq!(no_gen, "<|im_start|>user\nHi<|im_end|>\n");

    assert_eq!(strip_qwen4_thinking("<think>scratchpad</think>Final answer"), "Final answer");
}

#[test]
fn test_synthetic_mini_qwen4_gguf_roundtrip() {
    let spec = MiniQwen4Spec::default();
    let bytes = build_mini_qwen4_gguf(&spec);
    let gguf = GgufFile::from_bytes(bytes).unwrap();

    assert_eq!(gguf.get_str("general.architecture"), Some("qwen4exp"));
    assert_eq!(gguf.get_u32("qwen4exp.block_count"), Some(5));
    assert_eq!(gguf.get_u32("qwen4exp.nextn_predict_layers"), Some(1));
    assert_eq!(gguf.get_u32("qwen4exp.embedding_length"), Some(256));
    assert_eq!(gguf.get_u32("qwen4exp.hyper_connection.count"), Some(4));
    assert_eq!(gguf.get_u32("qwen4exp.attention.indexer.top_k"), Some(8));
    assert_eq!(
        gguf.require_tensor("per_layer_token_embd.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q5_0
    );
    assert_eq!(
        gguf.require_tensor("blk.1.ple_conv1d.weight")
            .unwrap()
            .ggml_type,
        GgmlType::F16
    );
    assert_eq!(
        gguf.require_tensor("output_hc_down.weight")
            .unwrap()
            .ggml_type,
        GgmlType::BF16
    );
    assert_eq!(
        gguf.require_tensor("blk.0.ffn_gate_exps.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q4_K
    );
    assert_eq!(
        gguf.require_tensor("blk.2.ffn_gate_exps.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q6_K
    );
    assert_eq!(
        gguf.require_tensor("blk.3.ffn_up_exps.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q8_0
    );
    assert_eq!(
        gguf.require_tensor("blk.4.ffn_gate_exps.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q4_0
    );
    assert!(gguf.tensor("blk.0.attn_qkv_gate.weight").is_some());
    assert!(gguf.tensor("blk.3.attn_q.weight").is_some());
    assert!(gguf.tensor("blk.3.indexer.q_proj.weight").is_some());
    assert!(gguf.tensor("blk.4.nextn.eh_proj.weight").is_some());
    assert!(gguf.tensor("blk.4.nextn.hc_head_up.weight").is_some());

    // Dequantize PLE Q5_0 table and verify finite values
    let ple_f32 = gguf.dequantize_tensor("per_layer_token_embd.weight").unwrap();
    assert_eq!(ple_f32.len(), 64 * (37 + 41 + 43 + 47));
    assert!(ple_f32.iter().all(|v| v.is_finite()));

    // Verify tokenizer + chat template round-trip on synthetic Qwen4 GGUF
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(tok.kind(), TokenizerKind::Gpt2Bpe);
    assert!(tok.ignore_merges());
    assert!(!tok.add_bos_token());
    let prompt = format_qwen4_chat(&[ChatMessage::user("hello world!")], false);
    let ids = tok.encode(&prompt, false).unwrap();
    assert_eq!(tok.decode(&ids, false).unwrap(), prompt);

    // Compact d=128 spec also builds and validates cleanly
    let compact_gguf = GgufFile::from_bytes(build_mini_qwen4_gguf(&MiniQwen4Spec::compact_d128()))
        .unwrap();
    assert_eq!(compact_gguf.get_u32("qwen4exp.embedding_length"), Some(128));
    assert_eq!(
        compact_gguf
            .require_tensor("per_layer_token_embd.weight")
            .unwrap()
            .ggml_type,
        GgmlType::Q5_0
    );
}

#[test]
fn test_qwen4_pack_layouts_roundtrip_bit_exact() {
    fn deterministic_blocks(ty: GgmlType, total_elems: usize, mut seed: u64) -> Vec<u8> {
        let be = ty.block_size();
        let bb = ty.type_size();
        let nb = total_elems / be;
        let mut out = vec![0u8; nb * bb];
        let d_bits = f16::from_f32(0.0625).to_le_bytes();
        let dmin_bits = f16::from_f32(0.03125).to_le_bytes();
        for b in 0..nb {
            let blk = &mut out[b * bb..(b + 1) * bb];
            for byte in blk.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *byte = (seed >> 32) as u8;
            }
            match ty {
                GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::Q4_0 => {
                    blk[0..2].copy_from_slice(&d_bits);
                }
                GgmlType::Q4_K | GgmlType::Q5_K => {
                    blk[0..2].copy_from_slice(&d_bits);
                    blk[2..4].copy_from_slice(&dmin_bits);
                }
                GgmlType::Q6_K => {
                    blk[208..210].copy_from_slice(&d_bits);
                }
                _ => {}
            }
        }
        out
    }

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "qwen4exp")
        .kv_u32("qwen4exp.embedding_length", 256);

    // CPU-only PLE must be excluded from Qwen4 packs.
    let ple_bytes = deterministic_blocks(GgmlType::Q4_0, 32 * 4, 1);
    b.add_raw_tensor("per_layer_token_embd.weight", &[32, 4], GgmlType::Q4_0, ple_bytes);

    // HC down stream-major (Q5_K & Q6_K)
    let hc_dn_q5k = deterministic_blocks(GgmlType::Q5_K, 1024 * 8, 2);
    let hc_dn_q6k = deterministic_blocks(GgmlType::Q6_K, 1024 * 4, 3);
    let hc_dn_q4k = deterministic_blocks(GgmlType::Q4_K, 1024 * 4, 4);
    b.add_raw_tensor("blk.0.hc_attn_down_inject.weight", &[1024, 8], GgmlType::Q5_K, hc_dn_q5k);
    b.add_raw_tensor("output_hc_down.weight", &[1024, 4], GgmlType::Q6_K, hc_dn_q6k);
    b.add_raw_tensor("blk.1.nextn.hc_head_down.weight", &[1024, 4], GgmlType::Q4_K, hc_dn_q4k);

    // HC up column-major (Q5_K & Q6_K)
    let hc_up_q5k = deterministic_blocks(GgmlType::Q5_K, 256 * 16, 5);
    let hc_up_q6k = deterministic_blocks(GgmlType::Q6_K, 256 * 16, 6);
    b.add_raw_tensor("blk.0.hc_attn_up.weight", &[256, 16], GgmlType::Q5_K, hc_up_q5k);
    b.add_raw_tensor("output_hc_up.weight", &[256, 16], GgmlType::Q6_K, hc_up_q6k);

    // MoE layer 0: IQ2_S gate+up, IQ3_XXS down, F32 router (must stay F32 Raw), Q6_K shared expert
    let n_exp = 3usize;
    let d = 256usize;
    let ff = 4usize;
    let g0 = deterministic_blocks(GgmlType::IQ2_S, d * ff * n_exp, 7);
    let u0 = deterministic_blocks(GgmlType::IQ2_S, d * ff * n_exp, 8);
    let dn0 = deterministic_blocks(GgmlType::IQ3_XXS, d * ff * n_exp, 9);
    let router0: Vec<u8> = (0..(d * n_exp))
        .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
        .collect();
    let sh0 = deterministic_blocks(GgmlType::Q6_K, d * ff, 10);
    b.add_raw_tensor(
        "blk.0.ffn_gate_exps.weight",
        &[d as u64, ff as u64, n_exp as u64],
        GgmlType::IQ2_S,
        g0,
    );
    b.add_raw_tensor(
        "blk.0.ffn_up_exps.weight",
        &[d as u64, ff as u64, n_exp as u64],
        GgmlType::IQ2_S,
        u0,
    );
    b.add_raw_tensor(
        "blk.0.ffn_down_exps.weight",
        &[d as u64, ff as u64, n_exp as u64],
        GgmlType::IQ3_XXS,
        dn0,
    );
    b.add_raw_tensor("blk.0.ffn_gate_inp.weight", &[d as u64, n_exp as u64], GgmlType::F32, router0);
    b.add_raw_tensor("blk.0.ffn_gate_shexp.weight", &[d as u64, ff as u64], GgmlType::Q6_K, sh0);

    // MoE layer 1: IQ2_XS gate+up and down
    let g1 = deterministic_blocks(GgmlType::IQ2_XS, d * ff * 2, 11);
    let u1 = deterministic_blocks(GgmlType::IQ2_XS, d * ff * 2, 12);
    let dn1 = deterministic_blocks(GgmlType::IQ2_XS, d * ff * 2, 13);
    b.add_raw_tensor(
        "blk.1.ffn_gate_exps.weight",
        &[d as u64, ff as u64, 2],
        GgmlType::IQ2_XS,
        g1,
    );
    b.add_raw_tensor(
        "blk.1.ffn_up_exps.weight",
        &[d as u64, ff as u64, 2],
        GgmlType::IQ2_XS,
        u1,
    );
    b.add_raw_tensor(
        "blk.1.ffn_down_exps.weight",
        &[d as u64, ff as u64, 2],
        GgmlType::IQ2_XS,
        dn1,
    );

    let gguf = GgufFile::from_bytes(b.build()).unwrap();
    let packed_bytes = LoopyPack::build_to_bytes(&gguf).unwrap();
    let pack = LoopyPack::from_bytes(packed_bytes).unwrap();

    assert!(pack.entry("per_layer_token_embd.weight").is_none());
    assert!(matches!(
        pack.entry("blk.0.ffn_gate_inp.weight").unwrap().layout,
        PackedLayout::Raw { ggml_type: GgmlType::F32, .. }
    ));

    for name in [
        "blk.0.hc_attn_down_inject.weight",
        "output_hc_down.weight",
        "blk.1.nextn.hc_head_down.weight",
    ] {
        assert!(matches!(pack.entry(name).unwrap().layout, PackedLayout::Qwen4HcDownStream { .. }));
        assert_eq!(gguf.dequantize_tensor(name).unwrap(), pack.dequantize_entry_to_f32(name).unwrap());
    }
    for name in ["blk.0.hc_attn_up.weight", "output_hc_up.weight"] {
        assert!(matches!(pack.entry(name).unwrap().layout, PackedLayout::Qwen4HcUpColMajor { .. }));
        assert_eq!(gguf.dequantize_tensor(name).unwrap(), pack.dequantize_entry_to_f32(name).unwrap());
    }
    assert_eq!(
        gguf.dequantize_tensor("blk.0.ffn_gate_inp.weight").unwrap(),
        pack.dequantize_entry_to_f32("blk.0.ffn_gate_inp.weight").unwrap()
    );
    assert_eq!(
        gguf.dequantize_tensor("blk.0.ffn_gate_shexp.weight").unwrap(),
        pack.dequantize_entry_to_f32("blk.0.ffn_gate_shexp.weight").unwrap()
    );

    for (layer, ne) in [(0usize, 3usize), (1usize, 2usize)] {
        let raw_g = gguf.dequantize_tensor(&format!("blk.{layer}.ffn_gate_exps.weight")).unwrap();
        let raw_u = gguf.dequantize_tensor(&format!("blk.{layer}.ffn_up_exps.weight")).unwrap();
        let raw_dn = gguf.dequantize_tensor(&format!("blk.{layer}.ffn_down_exps.weight")).unwrap();
        let mat_elems = d * ff;
        for e in 0..ne {
            let (pg, pu) = pack.dequantize_qwen4_moe_gate_up(layer, e).unwrap();
            let pdn = pack.dequantize_qwen4_moe_down(layer, e).unwrap();
            assert_eq!(pg.as_slice(), &raw_g[e * mat_elems..(e + 1) * mat_elems]);
            assert_eq!(pu.as_slice(), &raw_u[e * mat_elems..(e + 1) * mat_elems]);
            assert_eq!(pdn.as_slice(), &raw_dn[e * mat_elems..(e + 1) * mat_elems]);
        }
    }

    // Packing MiniQwen4Spec also excludes PLE and preserves every GPU tensor.
    let mini_gguf = GgufFile::from_bytes(build_mini_qwen4_gguf(&MiniQwen4Spec::default())).unwrap();
    let mini_pack = LoopyPack::from_bytes(LoopyPack::build_to_bytes(&mini_gguf).unwrap()).unwrap();
    assert!(mini_pack.entry("per_layer_token_embd.weight").is_none());
    assert!(mini_pack.entry("token_embd.weight").is_some());
}

#[test]
fn test_inkling2_pack_layouts_roundtrip_bit_exact() {
    fn tile_fixture_blocks(stem: &str, total_bytes: usize) -> Vec<u8> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/ggml_dequant")
            .join(format!("{stem}_model.blocks"));
        let src = std::fs::read(path).expect("model fixture blocks");
        let mut out = Vec::with_capacity(total_bytes);
        while out.len() < total_bytes {
            let take = (total_bytes - out.len()).min(src.len());
            out.extend_from_slice(&src[..take]);
        }
        out
    }

    fn bf16_exact_f32_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sign = ((s >> 63) as u32) << 31;
            let exp = (120u32 + (((s >> 56) as u32) & 0x0F)) << 23;
            let mant = (((s >> 48) as u32) & 0x7F) << 16;
            out.extend_from_slice(&(sign | exp | mant).to_le_bytes());
        }
        out
    }

    fn assert_bits_eq(got: &[f32], want: &[f32], ctx: &str) {
        assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{ctx}[{i}]: {g} != {w}");
        }
    }

    let mut b = GgufBuilder::new()
        .kv_str("general.architecture", "inkling2_loop")
        .kv_u32("inkling2_loop.embedding_length", 256);

    let router_bytes = bf16_exact_f32_bytes(256 * 8, 1);
    let cd_bf16 = bf16_exact_f32_bytes(512 * 4, 2);
    let cg_bf16 = bf16_exact_f32_bytes(4 * 256, 3);
    let cf_bf16 = bf16_exact_f32_bytes(4 * 256, 4);
    let msg_q_f32: Vec<u8> = (0..(4 * 256))
        .flat_map(|i| ((i as f32) * 0.1234567 + 0.0001).to_le_bytes())
        .collect();
    let cd_f32: Vec<u8> = (0..(512 * 4))
        .flat_map(|i| ((i as f32) * 0.013579 + 0.0001).to_le_bytes())
        .collect();

    b.add_raw_tensor("blk.0.ffn_gate_inp.weight", &[256, 8], GgmlType::F32, router_bytes);
    b.add_raw_tensor("blk.0.loop_q_ctrl_down.weight", &[512, 4], GgmlType::F32, cd_bf16);
    b.add_raw_tensor("blk.0.loop_q_ctrl_gain.weight", &[4, 256], GgmlType::F32, cg_bf16);
    b.add_raw_tensor("blk.0.loop_q_ctrl_forget.weight", &[4, 256], GgmlType::F32, cf_bf16);
    b.add_raw_tensor("blk.0.loop_msg_query.weight", &[4, 256], GgmlType::F32, msg_q_f32);
    b.add_raw_tensor("blk.0.loop_k_ctrl_down.weight", &[512, 4], GgmlType::F32, cd_f32);

    let gu_types = [
        (0usize, GgmlType::IQ2_XXS, "iq2_xxs"),
        (1usize, GgmlType::IQ2_XS, "iq2_xs"),
        (2usize, GgmlType::IQ2_S, "iq2_s"),
        (3usize, GgmlType::IQ3_XXS, "iq3_xxs"),
    ];
    let d_gu = 256usize;
    let ff_gu = 4usize;
    let ne_gu = 3usize;
    for (layer, ty, stem) in gu_types {
        let n_bytes = (d_gu / ty.block_size()) * ty.type_size() * (2 * ff_gu) * ne_gu;
        b.add_raw_tensor(
            format!("blk.{layer}.ffn_gate_up_exps.weight"),
            &[d_gu as u64, (2 * ff_gu) as u64, ne_gu as u64],
            ty,
            tile_fixture_blocks(stem, n_bytes),
        );
    }

    // MoE down: ff = 1152 (not divisible by 256) with NVFP4 and IQ4_NL real fixtures.
    let d_dn = 64usize;
    let ff_dn = 1152usize;
    let ne_dn = 2usize;
    let nvfp4_bytes = (ff_dn / 64) * 36 * d_dn * ne_dn;
    let iq4nl_bytes = (ff_dn / 32) * 18 * d_dn * ne_dn;
    b.add_raw_tensor(
        "blk.0.ffn_down_exps.weight",
        &[ff_dn as u64, d_dn as u64, ne_dn as u64],
        GgmlType::NVFP4,
        tile_fixture_blocks("nvfp4", nvfp4_bytes),
    );
    b.add_raw_tensor(
        "blk.1.ffn_down_exps.weight",
        &[ff_dn as u64, d_dn as u64, ne_dn as u64],
        GgmlType::IQ4_NL,
        tile_fixture_blocks("iq4_nl", iq4nl_bytes),
    );
    let scale0: Vec<u8> = [0.25f32, 0.5f32].iter().flat_map(|v| v.to_le_bytes()).collect();
    b.add_raw_tensor("blk.0.ffn_down_exps.scale", &[2], GgmlType::F32, scale0);

    let gguf = GgufFile::from_bytes(b.build()).unwrap();
    let pack = LoopyPack::from_bytes(LoopyPack::build_to_bytes(&gguf).unwrap()).unwrap();

    for (name, exp_trans) in [
        ("blk.0.ffn_gate_inp.weight", false),
        ("blk.0.loop_q_ctrl_down.weight", false),
        ("blk.0.loop_q_ctrl_gain.weight", true),
        ("blk.0.loop_q_ctrl_forget.weight", true),
    ] {
        assert!(
            matches!(
                pack.entry(name).unwrap().layout,
                PackedLayout::Inkling2Bf16Mat { transposed, .. } if transposed == exp_trans
            ),
            "{name} expected Inkling2Bf16Mat(transposed={exp_trans})"
        );
        assert_bits_eq(
            &pack.dequantize_entry_to_f32(name).unwrap(),
            &gguf.dequantize_tensor(name).unwrap(),
            name,
        );
    }

    for name in [
        "blk.0.loop_msg_query.weight",
        "blk.0.loop_k_ctrl_down.weight",
        "blk.0.ffn_down_exps.scale",
    ] {
        assert!(matches!(
            pack.entry(name).unwrap().layout,
            PackedLayout::Raw { ggml_type: GgmlType::F32, .. }
        ));
        assert_bits_eq(
            &pack.dequantize_entry_to_f32(name).unwrap(),
            &gguf.dequantize_tensor(name).unwrap(),
            name,
        );
    }

    for (layer, ty, _) in gu_types {
        let entry = pack.entry(&format!("blk.{layer}.moe_gu_packed")).unwrap();
        assert!(matches!(
            entry.layout,
            PackedLayout::Inkling2MoeGateUpPair { ggml_type, .. } if ggml_type == ty
        ));
        let raw_gu = gguf
            .dequantize_tensor(&format!("blk.{layer}.ffn_gate_up_exps.weight"))
            .unwrap();
        let half_elems = ff_gu * d_gu;
        for e in 0..ne_gu {
            let (pg, pu) = pack.dequantize_inkling2_moe_gate_up_expert(layer, e).unwrap();
            let base = e * 2 * half_elems;
            assert_bits_eq(&pg, &raw_gu[base..base + half_elems], &format!("gu_g_l{layer}_e{e}"));
            assert_bits_eq(
                &pu,
                &raw_gu[base + half_elems..base + 2 * half_elems],
                &format!("gu_u_l{layer}_e{e}"),
            );
        }
    }

    assert!(matches!(
        pack.entry("blk.0.moe_down_packed").unwrap().layout,
        PackedLayout::Inkling2MoeDownNvfp4 { moe_ff: 1152, .. }
    ));
    assert!(matches!(
        pack.entry("blk.1.moe_down_packed").unwrap().layout,
        PackedLayout::Inkling2MoeDownIq4Nl { moe_ff: 1152, .. }
    ));
    for (layer, n_exp) in [(0usize, ne_dn), (1usize, ne_dn)] {
        let raw_dn = gguf
            .dequantize_tensor(&format!("blk.{layer}.ffn_down_exps.weight"))
            .unwrap();
        let mat_elems = d_dn * ff_dn;
        for e in 0..n_exp {
            let pdn = pack.dequantize_inkling2_moe_down_expert(layer, e).unwrap();
            assert_bits_eq(
                &pdn,
                &raw_dn[e * mat_elems..(e + 1) * mat_elems],
                &format!("dn_l{layer}_e{e}"),
            );
        }
    }

    // MiniInkling2Spec packs NVFP4 down layers cleanly and keeps Q8_0 layers Raw.
    let mini_spec = MiniInkling2Spec::default();
    let mini_gguf = GgufFile::from_bytes(build_mini_inkling2_gguf(&mini_spec)).unwrap();
    let mini_pack = LoopyPack::from_bytes(LoopyPack::build_to_bytes(&mini_gguf).unwrap()).unwrap();
    for layer in 0..mini_spec.nvfp4_expert_layers {
        assert!(matches!(
            mini_pack.entry(&format!("blk.{layer}.moe_down_packed")).unwrap().layout,
            PackedLayout::Inkling2MoeDownNvfp4 { .. }
        ));
        let raw_dn = mini_gguf
            .dequantize_tensor(&format!("blk.{layer}.ffn_down_exps.weight"))
            .unwrap();
        let mat_elems = mini_spec.hidden_size * mini_spec.expert_ff;
        for e in 0..mini_spec.n_experts {
            let pdn = mini_pack.dequantize_inkling2_moe_down_expert(layer, e).unwrap();
            assert_bits_eq(
                &pdn,
                &raw_dn[e * mat_elems..(e + 1) * mat_elems],
                &format!("mini_dn_l{layer}_e{e}"),
            );
        }
    }
    assert!(matches!(
        mini_pack
            .entry(&format!("blk.{}.ffn_down_exps.weight", mini_spec.nvfp4_expert_layers))
            .unwrap()
            .layout,
        PackedLayout::Raw { ggml_type: GgmlType::Q8_0, .. }
    ));
}

/// Maps the single-byte "collapsed" alphabet llama.cpp feeds to `std::regex` back to real text:
/// 0xD0 other, 0xD1 number, 0xD2 uncased letter, 0xD3 punctuation, 0xD4 mark, 0xD5 symbol,
/// 0xD6 upper case letter, 0xD7 lower case letter, 0x0B non-ASCII whitespace.
fn gpt4o_collapsed_to_text(hex: &str) -> String {
    let mut out = String::new();
    for k in (0..hex.len()).step_by(2) {
        let b = u8::from_str_radix(&hex[k..k + 2], 16).unwrap();
        out.push(match b {
            0xD0 => '\u{200B}',
            0xD1 => '\u{0663}',
            0xD2 => '中',
            0xD3 => '。',
            0xD4 => '\u{0301}',
            0xD5 => '€',
            0xD6 => 'É',
            0xD7 => 'é',
            0x0B => '\u{00A0}',
            b => b as char,
        });
    }
    out
}

const GPT4O_STD_REGEX_VECTORS: &[&str] = &[
    "0a4c425a2f4d6c74d2:1,3,5",
    "d1205f7ad362:1,2,1,2",
    "d239415a7a546d74d0:1,1,3,3,1",
    "2d76d14d736c2f2745:2,1,3,2,1",
    "737345:2,1",
    "453120d4:1,1,2",
    "2e545f314c2061d1212c:2,1,1,1,2,1,2",
    "2e5f207454392d52d2422e:2,2,1,1,3,1,1",
    "0dd06c4453:1,2,2",
    "74526456416561d0:1,2,4,1",
    "27d15f44d5656dd05676:1,1,2,3,3",
    "d62d5f0ad620452e422f:1,3,1,2,2,1",
    "42d131625f:1,2,1,1",
    "d27a6cd720644453657674:4,2,5",
    "0d5ad3522dd0393973d57a:1,1,2,2,2,1,2",
    "727673274c42d420:3,4,1",
    "2fd35f52d121:3,1,1,1",
    "52d25f2d:2,2",
    "650b4d0b54452d452d:1,2,3,2,1",
    "2072730d530b74454d090b62:3,1,1,2,2,1,2",
    "2f:1",
    "5fd3d3720a440a4d:3,1,1,1,1,1",
    "656554:2,1",
    "44642e:2,1",
    "6121d45f540b76760a20:1,2,2,3,1,1",
    "4d61:2",
    "743909:1,1,1",
    "5221d20a5f744454:1,2,1,2,2",
    "0d44d62e2c21d32f610b6c:1,2,5,1,2",
    "7353620d64610b766462d2d0:1,2,1,2,5,1",
    "d25220200b:1,1,3",
    "d276:2",
    "745f:1,1",
    "d12e2f414d:1,2,2",
    "425627:2,1",
    "76:1",
    "56d66d416d:3,2",
    "560a092f200b205a:1,1,1,1,2,2",
    "d6:1",
    "6562727a2cd20b5a65:4,2,3",
    "0b3109722e615a0921:1,1,2,2,1,1,1",
    "74:1",
    "546164d66145742ed45265:5,2,4",
    "d6d4612cd5:3,2",
    "d265:2",
    "654476d22c0b204231:1,3,1,1,2,1",
    "d4270944d06dd3d76c0a:1,1,2,2,3,1",
    "31625a72d0:1,1,2,1",
];

#[test]
fn test_gpt4o_pretokenizer_chunks() {
    let split = |s: &str| -> Vec<String> {
        let mut out = Vec::new();
        for_each_gpt4o_chunk(s, |c| out.push(c.to_string()));
        out
    };

    assert_eq!(
        split("don't I've we'LL he'D IT'S they'RE I'm"),
        vec!["don't", " I've", " we'LL", " he'D", " IT'S", " they'RE", " I'm"]
    );
    assert_eq!(split("DON'T Stop"), vec!["DON'T", " Stop"]);
    assert_eq!(split("hello, world!\n"), vec!["hello", ",", " world", "!\n"]);
    assert_eq!(split("1234567"), vec!["123", "456", "7"]);
    assert_eq!(split("   123"), vec!["  ", " ", "123"]);
    assert_eq!(split("٣٤٥٦ ½"), vec!["٣٤٥", "٦", " ", "½"]);
    assert_eq!(split("   \n\n  foo"), vec!["   \n\n", " ", " foo"]);
    assert_eq!(split("foo  "), vec!["foo", "  "]);
    assert_eq!(split("a + b"), vec!["a", " +", " b"]);
    assert_eq!(split("a++b"), vec!["a", "++", "b"]);
    assert_eq!(split("  .foo"), vec![" ", " .", "foo"]);
    assert_eq!(split("\t.foo"), vec!["\t", ".foo"]);
    assert_eq!(split("a\u{00A0}b \r\n\tc"), vec!["a", "\u{00A0}b", " \r\n", "\tc"]);
    assert_eq!(
        split("x = y/2;\n//done\n"),
        vec!["x", " =", " y", "/", "2", ";\n//", "done", "\n"]
    );
    assert_eq!(
        split("HTMLParser helloWorld XMLHttp"),
        vec!["HTMLParser", " hello", "World", " XMLHttp"]
    );
    assert_eq!(
        split("café e\u{0301} 你好42"),
        vec!["café", " e\u{0301}", " 你好", "42"]
    );
    assert_eq!(split("ÉCOLE École COLÉ"), vec!["É", "COLE", " École", " COLÉ"]);
    assert_eq!(split(""), Vec::<String>::new());

    for line in GPT4O_STD_REGEX_VECTORS {
        let (hex, lens) = line.split_once(':').unwrap();
        let text = gpt4o_collapsed_to_text(hex);
        let want: Vec<usize> = lens.split(',').map(|v| v.parse().unwrap()).collect();
        let mut got = Vec::new();
        for_each_gpt4o_chunk(&text, |c| got.push(c.chars().count()));
        assert_eq!(got, want, "vector {hex} text {text:?}");
        assert_eq!(split(&text).concat(), text);
    }
}

#[test]
fn test_inkling2_tokenizer_pretype() {
    let mut tokens = Vec::new();
    let mut ttypes = Vec::new();
    for b in 0u8..=255u8 {
        tokens.push(gpt2_byte_to_char(b).to_string());
        ttypes.push(1i32);
    }
    let mut add = |tok: &str, ty: i32| -> u32 {
        tokens.push(tok.to_string());
        ttypes.push(ty);
        (tokens.len() - 1) as u32
    };
    let pad_id = add("<|endoftext|>", 3);
    let user_id = add("<|message_user|>", 3);
    let text_id = add("<|content_text|>", 3);
    let end_msg_id = add("<|end_message|>", 3);
    let eos_id = add("<|content_model_end_sampling|>", 3);
    let bos_id = add("<|begin_of_text|>", 3);
    let dont_id = add("Ġdon't", 1);
    let n123_id = add("123", 1);
    let hi_id = add("hi", 1);

    let build_tok = |pre: &str, add_bos: Option<bool>, bos: Option<u32>| {
        let mut b = GgufBuilder::new()
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_str("tokenizer.ggml.pre", pre)
            .kv_array("tokenizer.ggml.tokens", GgufArray::String(tokens.clone()))
            .kv_array("tokenizer.ggml.token_type", GgufArray::I32(ttypes.clone()))
            .kv_array(
                "tokenizer.ggml.merges",
                GgufArray::String(vec!["h i".to_string()]),
            )
            .kv_u32("tokenizer.ggml.eos_token_id", eos_id)
            .kv_u32("tokenizer.ggml.padding_token_id", pad_id);
        if let Some(v) = add_bos {
            b = b.kv_bool("tokenizer.ggml.add_bos_token", v);
        }
        if let Some(v) = bos {
            b = b.kv_u32("tokenizer.ggml.bos_token_id", v);
        }
        Tokenizer::from_gguf(&GgufFile::from_bytes(b.build()).unwrap()).unwrap()
    };

    let tok = build_tok("inkling2", None, None);
    assert_eq!(tok.kind(), TokenizerKind::Gpt2Bpe);
    assert_eq!(tok.pre_type(), Some("inkling2"));
    assert!(tok.ignore_merges());
    assert!(!tok.add_bos_token());
    assert!(tok.is_stop_token(eos_id));
    assert!(tok.is_eog_token(eos_id));
    assert!(!tok.is_stop_token(end_msg_id));

    assert!(!build_tok("inkling2", Some(true), None).add_bos_token());
    assert!(build_tok("inkling2", Some(true), Some(bos_id)).add_bos_token());
    assert!(!build_tok("inkling2", Some(false), Some(bos_id)).add_bos_token());
    assert!(build_tok("qwen4", Some(true), None).add_bos_token());

    let ids = tok.encode("hi don't", false).unwrap();
    assert_eq!(ids, vec![hi_id, dont_id]);
    assert_eq!(tok.decode(&ids, true).unwrap(), "hi don't");
    let qwen = build_tok("qwen4", None, None);
    assert!(!qwen.encode("hi don't", false).unwrap().contains(&dont_id));

    assert_eq!(tok.encode("1234", false).unwrap(), vec![n123_id, b'4' as u32]);
    assert_eq!(qwen.encode("1234", false).unwrap().len(), 4);

    let prompt = "<|message_user|><|content_text|>hi 1234<|end_message|>";
    let ids = tok.encode(prompt, tok.add_bos_token()).unwrap();
    assert_eq!(tok.token_to_id("Ġ"), Some(b' ' as u32));
    assert_eq!(
        ids,
        vec![user_id, text_id, hi_id, b' ' as u32, n123_id, b'4' as u32, end_msg_id]
    );
    assert_eq!(tok.decode(&ids, false).unwrap(), prompt);
    assert_eq!(tok.decode(&ids, true).unwrap(), "hi 1234");
    let raw = tok.encode_with_options("<|end_message|>", false, false).unwrap();
    assert!(!raw.contains(&end_msg_id));
    assert_eq!(tok.decode(&raw, true).unwrap(), "<|end_message|>");

    let sample = "Hello 🚀 你好 café!\nÉCOLE x=1234567/2\r\n";
    let ids = tok.encode(sample, false).unwrap();
    assert_eq!(tok.decode(&ids, true).unwrap(), sample);
    let mut stream = tok.stream_decoder(true);
    let mut streamed = String::new();
    for id in ids {
        streamed.push_str(&stream.push(id));
    }
    streamed.push_str(&stream.finish());
    assert_eq!(streamed, sample);
}

#[test]
fn test_inkling2_chat_template_and_strip_thinking() {
    let thinking = ChatFormatOptions {
        add_generation_prompt: true,
        enable_thinking: true,
        include_bos_token: false,
    };
    let sys_user = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("What is 2+2?"),
    ];
    assert_eq!(
        format_inkling2_chat(&sys_user, thinking),
        "<|message_system|><|content_text|>Be concise.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>What is 2+2?<|end_message|>"
    );
    assert_eq!(
        format_inkling2_chat(&sys_user, ChatFormatOptions::default()),
        "<|message_system|><|content_text|>Be concise.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
         <|message_user|><|content_text|>What is 2+2?<|end_message|>"
    );
    assert_eq!(
        format_inkling2_chat(
            &sys_user,
            ChatFormatOptions { add_generation_prompt: false, ..thinking }
        ),
        format_inkling2_chat(&sys_user, thinking)
    );

    let multi = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("What is 2+2?"),
        ChatMessage::assistant(
            "<|message_model|><|content_thinking|>2+2=4<|end_message|>\
             <|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>",
        ),
        ChatMessage::user("And 3+3?"),
    ];
    assert_eq!(
        format_inkling2_chat(&multi, thinking),
        "<|message_system|><|content_text|>Be concise.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>What is 2+2?<|end_message|>\
         <|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>\
         <|message_user|><|content_text|>And 3+3?<|end_message|>"
    );

    let tool = vec![
        ChatMessage::user("Weather?"),
        ChatMessage::assistant("Checking."),
        ChatMessage::new(ChatRole::Tool, "{\"temp\":21}"),
        ChatMessage::user("Thanks"),
    ];
    assert_eq!(
        format_inkling2_chat(&tool, thinking),
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>Weather?<|end_message|>\
         <|message_model|><|content_text|>Checking.<|end_message|><|content_model_end_sampling|>\
         <|message_tool|><|content_text|>{\"temp\":21}<|end_message|>\
         <|message_user|><|content_text|>Thanks<|end_message|>"
    );

    let systems = vec![
        ChatMessage::system("A"),
        ChatMessage::new(ChatRole::Developer, "B"),
        ChatMessage::user("Hi"),
        ChatMessage::system("C"),
    ];
    assert_eq!(
        format_inkling2_chat(&systems, thinking),
        "<|message_system|><|content_text|>A<|end_message|>\
         <|message_system|><|content_text|>B<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>Hi<|end_message|>\
         <|message_system|><|content_text|>C<|end_message|>"
    );
    assert_eq!(
        format_inkling2_chat(&[ChatMessage::system("Rules.")], thinking),
        "<|message_system|><|content_text|>Rules.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
    );
    assert_eq!(
        format_inkling2_chat(&[], thinking),
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
    );
    assert_eq!(
        format_inkling2_chat(&[ChatMessage::user("Hi"), ChatMessage::assistant("")], thinking),
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
         <|message_user|><|content_text|>Hi<|end_message|>\
         <|message_model|><|content_text|><|end_message|><|content_model_end_sampling|>"
    );

    let hi = [ChatMessage::user("Hi")];
    let effort_line = |effort: f32| -> String {
        let s = format_inkling2_chat_with_effort(&hi, effort);
        let start = s.find("level: ").unwrap() + "level: ".len();
        s[start..s.find("<|end_message|>").unwrap()].to_string()
    };
    assert_eq!(INKLING2_DEFAULT_REASONING_EFFORT, 0.9);
    assert_eq!(effort_line(inkling2_effort_from_name("none").unwrap()), "0");
    assert_eq!(effort_line(inkling2_effort_from_name("minimal").unwrap()), "0.1");
    assert_eq!(effort_line(inkling2_effort_from_name("low").unwrap()), "0.2");
    assert_eq!(effort_line(inkling2_effort_from_name(" medium ").unwrap()), "0.7");
    assert_eq!(effort_line(inkling2_effort_from_name("high").unwrap()), "0.9");
    assert_eq!(effort_line(inkling2_effort_from_name("xhigh").unwrap()), "0.99");
    assert_eq!(effort_line(inkling2_effort_from_name("max").unwrap()), "0.99");
    assert_eq!(inkling2_effort_from_name("extreme"), None);
    assert_eq!(effort_line(0.5), "0.5");
    assert_eq!(effort_line(0.25), "0.25");
    assert_eq!(effort_line(5.0), "0.99");
    assert_eq!(effort_line(-1.0), "0");
    assert_eq!(effort_line(f32::NAN), "0.9");

    let raw = "<|message_model|><|content_thinking|>step 1<|end_message|>\
               <|message_model|><|content_thinking|> step 2<|end_message|>\
               <|message_model|><|content_text|>Final <|end_message|>\
               <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{}}<|end_message|>\
               <|message_model|><|content_text|>answer<|end_message|><|content_model_end_sampling|>";
    assert_eq!(
        split_inkling2_response(raw),
        ("step 1 step 2".to_string(), "Final answer".to_string())
    );
    assert_eq!(strip_inkling2_thinking(raw), "Final answer");
    assert_eq!(
        split_inkling2_response("<|message_model|><|content_thinking|>half a thou"),
        ("half a thou".to_string(), String::new())
    );
    assert_eq!(
        split_inkling2_response(
            "<|message_model|><|content_thinking|>ok<|end_message|><|message_model|><|content_text|>par"
        ),
        ("ok".to_string(), "par".to_string())
    );
    assert_eq!(strip_inkling2_thinking("  plain answer\n"), "  plain answer\n");
    assert_eq!(strip_inkling2_thinking(""), "");
}

#[test]
fn test_qwen4_openai_chat_tools_reasoning_and_stream_decoder_preserving() {
    let tools = vec![ChatToolDef {
        name: "get_weather".to_string(),
        description: Some("Get current weather".to_string()),
        parameters: Some(serde_json::json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        })),
        strict: None,
    }];
    let msgs = vec![
        RichChatMessage::simple(ChatRole::System, "You are helpful."),
        RichChatMessage::simple(ChatRole::User, "Weather in SF and NYC?"),
        RichChatMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            reasoning_content: Some("Call both tools.".to_string()),
            tool_calls: vec![
                ChatToolCall {
                    id: Some("call_1".to_string()),
                    name: "get_weather".to_string(),
                    arguments: r#"{"city":"SF"}"#.to_string(),
                },
                ChatToolCall {
                    id: Some("call_2".to_string()),
                    name: "get_weather".to_string(),
                    arguments: r#"{"city":"NYC"}"#.to_string(),
                },
            ],
            tool_call_id: None,
            name: None,
        },
        RichChatMessage {
            role: ChatRole::Tool,
            content: "65F".to_string(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_2".to_string()),
            name: None,
        },
        RichChatMessage {
            role: ChatRole::Tool,
            content: "60F".to_string(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_1".to_string()),
            name: None,
        },
    ];
    let opts = OpenAiChatFormatOptions {
        add_generation_prompt: true,
        reasoning_effort: ReasoningEffort::Low,
        preserve_thinking: true,
        tools,
        tool_choice_instruction: None,
        json_instruction: None,
    };
    let rendered = format_qwen4_openai_chat(&msgs, &opts);
    assert!(rendered.starts_with("<|im_start|>system\nReasoning effort is set to low."));
    assert!(rendered.contains("<tools>\n{\"function\":{\"description\":\"Get current weather\""));
    assert!(rendered.contains("<function=get_weather>\n<parameter=city>\nSF\n</parameter>\n</function>"));
    // Contiguous tool results reordered to call_1 before call_2.
    let p1 = rendered.find("<|im_start|>tool\n60F").unwrap();
    let p2 = rendered.find("<|im_start|>tool\n65F").unwrap();
    assert!(p1 < p2);
    assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));

    // Sanity check Gemma4 OpenAI formatter as well.
    let g4 = format_gemma4_openai_chat(&msgs, &opts);
    assert!(g4.contains("<|think|>"));
    assert!(g4.contains("get_weather"));

    let bytes = GgufBuilder::new()
        .kv_str("general.architecture", "qwen4exp")
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_str("tokenizer.ggml.pre", "qwen4")
        .kv_array(
            "tokenizer.ggml.tokens",
            GgufArray::String(
                [
                    "<|endoftext|>",
                    "<|im_start|>",
                    "<|im_end|>",
                    "<think>",
                    "</think>",
                    "<tool_call>",
                    "</tool_call>",
                    "hi",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
            ),
        )
        .kv_array("tokenizer.ggml.token_type", GgufArray::I32(vec![3, 3, 3, 3, 3, 3, 3, 1]))
        .kv_array("tokenizer.ggml.merges", GgufArray::String(Vec::new()))
        .kv_u32("tokenizer.ggml.bos_token_id", 1)
        .kv_u32("tokenizer.ggml.eos_token_id", 2)
        .kv_bool("tokenizer.ggml.add_bos_token", false)
        .build();
    let gguf = GgufFile::from_bytes(bytes).unwrap();
    let tok = Tokenizer::from_gguf(&gguf).unwrap();
    let mut dec = tok.stream_decoder_preserving(&["<think>", "</think>", "<tool_call>", "</tool_call>"]);
    let mut out = String::new();
    for id in [3u32, 7, 4, 5, 6, 2] {
        out.push_str(&dec.push(id));
    }
    out.push_str(&dec.finish());
    assert_eq!(out, "<think>hi</think><tool_call></tool_call>");
}

struct SplitTempDir(PathBuf);

impl SplitTempDir {
    fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "loopy_split_gguf_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

impl Drop for SplitTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn build_split_shard_bytes(
    no: u32,
    count: u32,
    total_tensors: i32,
    alignment: Option<u32>,
    extra_kv: Option<(&str, &str)>,
    tensors: &[(&str, &[f32])],
) -> Vec<u8> {
    let mut b = GgufBuilder::new()
        .kv_u32("split.no", no)
        .kv_u32("split.count", count)
        .kv_i32("split.tensors.count", total_tensors);
    if let Some(a) = alignment {
        b = b.kv_u32("general.alignment", a);
    }
    if let Some((k, v)) = extra_kv {
        b = b.kv_str(k, v);
    }
    for (name, vals) in tensors {
        b.add_f32_tensor(*name, &[vals.len() as u64], vals);
    }
    b.build()
}

#[test]
fn test_split_gguf_two_shard_round_trip() {
    let dir = SplitTempDir::new("roundtrip");
    let shard0_bytes = build_split_shard_bytes(
        0,
        2,
        2,
        Some(64),
        Some(("general.name", "split-demo")),
        &[("a.weight", &[1.0, 2.0, 3.0, 4.0])],
    );
    let shard1_bytes = build_split_shard_bytes(
        1,
        2,
        2,
        None,
        Some(("general.name", "wrong-shard-name")),
        &[("b.weight", &[5.0, 6.0, 7.0, 8.0])],
    );
    let p0 = dir.write("demo-model-00001-of-00002.gguf", &shard0_bytes);
    let p1 = dir.write("demo-model-00002-of-00002.gguf", &shard1_bytes);

    for open_path in [&p0, &p1] {
        let g = GgufFile::open(open_path).unwrap();
        assert!(g.is_split());
        assert_eq!(g.shard_count(), 2);
        assert_eq!(g.alignment(), 64);
        assert_eq!(g.get_str("general.name"), Some("split-demo"));
        assert_eq!(g.shard_data_offset(0) % 64, 0);
        assert_eq!(g.shard_data_offset(1) % 32, 0);
        assert_eq!(g.file_len(), shard0_bytes.len() + shard1_bytes.len());
        assert_eq!(g.shard_file_len(0), shard0_bytes.len());
        assert_eq!(g.shard_file_len(1), shard1_bytes.len());
        assert!(g.shard_backing_file(0).is_some());
        assert!(g.shard_backing_file(1).is_some());

        let ta = g.require_tensor("a.weight").unwrap();
        let tb = g.require_tensor("b.weight").unwrap();
        assert_eq!(ta.shard_index, 0);
        assert_eq!(tb.shard_index, 1);
        assert_eq!(g.dequantize_tensor("a.weight").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(g.dequantize_tensor("b.weight").unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(g.tensor_data(tb).len(), 16);
        assert_eq!(g.total_tensor_bytes(), 32);
        assert_eq!(g.quant_type_counts(), vec![(GgmlType::F32, 2, 32)]);
    }

    // Verify fingerprint reacts to a single payload byte change in shard 1 without changing
    // file length or layout, and drop the existing mmap before rewriting the file on disk.
    let g_a = GgufFile::open(&p0).unwrap();
    let fp_a = LoopyPack::fingerprint_gguf(&g_a);
    let len_a = g_a.file_len();
    let off1_a = g_a.shard_data_offset(1);
    drop(g_a);
    let shard1_changed = build_split_shard_bytes(
        1,
        2,
        2,
        None,
        Some(("general.name", "wrong-shard-name")),
        &[("b.weight", &[5.0, 6.0, 7.0, 9.0])],
    );
    assert_eq!(shard1_changed.len(), shard1_bytes.len());
    dir.write("demo-model-00002-of-00002.gguf", &shard1_changed);
    let g_b = GgufFile::open(&p0).unwrap();
    assert_eq!(g_b.file_len(), len_a);
    assert_eq!(g_b.shard_data_offset(1), off1_a);
    assert_ne!(LoopyPack::fingerprint_gguf(&g_b), fp_a);

    assert!(matches!(
        LoopyPack::build_to_bytes(&g_b),
        Err(crate::GgufError::InvalidSplit(_))
    ));
    let pack_out = dir.0.join("nested_missing/out.lpack");
    assert!(matches!(
        LoopyPack::build_to_path(&g_b, &pack_out),
        Err(crate::GgufError::InvalidSplit(_))
    ));
    assert!(!pack_out.parent().unwrap().exists());
    assert!(matches!(
        LoopyPack::open_or_build(&g_b, Some(&pack_out)),
        Err(crate::GgufError::InvalidSplit(_))
    ));
}

#[test]
fn test_split_gguf_validation_errors() {
    // split.count == 1 is accepted as a single-file GGUF in both from_bytes and open.
    let single = build_split_shard_bytes(0, 1, 1, None, None, &[("only.weight", &[1.0])]);
    let g_single = GgufFile::from_bytes(single.clone()).unwrap();
    assert!(!g_single.is_split());
    assert_eq!(g_single.shard_count(), 1);

    // from_bytes rejects split.count > 1.
    let s0 = build_split_shard_bytes(0, 2, 2, None, None, &[("a", &[1.0])]);
    let s1 = build_split_shard_bytes(1, 2, 2, None, None, &[("b", &[2.0])]);
    assert!(matches!(
        GgufFile::from_bytes(s0.clone()),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Invalid metadata standalone cases.
    let mut b_zero = GgufBuilder::new().kv_u32("split.count", 0);
    b_zero.add_f32_tensor("a", &[1], &[1.0]);
    assert!(matches!(
        GgufFile::from_bytes(b_zero.build()),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // llama.cpp gguf-split --merge writes split.count=0, split.no=0, split.tensors.count=N.
    let merged = build_split_shard_bytes(0, 0, 1, None, None, &[("only.weight", &[1.0])]);
    let g_merged = GgufFile::from_bytes(merged.clone()).unwrap();
    assert!(!g_merged.is_split());
    assert_eq!(g_merged.shard_count(), 1);
    let dir_merged = SplitTempDir::new("merged");
    let p_merged = dir_merged.write("merged.gguf", &merged);
    let g_merged_disk = GgufFile::open(&p_merged).unwrap();
    assert!(!g_merged_disk.is_split());
    assert_eq!(g_merged_disk.shard_count(), 1);

    let mut b_neg = GgufBuilder::new()
        .kv_i32("split.no", -1)
        .kv_u32("split.count", 2)
        .kv_i32("split.tensors.count", 1);
    b_neg.add_f32_tensor("a", &[1], &[1.0]);
    assert!(matches!(
        GgufFile::from_bytes(b_neg.build()),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    let mut b_no_without_count = GgufBuilder::new().kv_u32("split.no", 0);
    b_no_without_count.add_f32_tensor("a", &[1], &[1.0]);
    assert!(matches!(
        GgufFile::from_bytes(b_no_without_count.build()),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    let mut b_too_many = GgufBuilder::new()
        .kv_u32("split.no", 0)
        .kv_u32("split.count", 257)
        .kv_i32("split.tensors.count", 1);
    b_too_many.add_f32_tensor("a", &[1], &[1.0]);
    assert!(matches!(
        GgufFile::from_bytes(b_too_many.build()),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Missing sibling shard.
    let dir_missing = SplitTempDir::new("missing");
    let p_missing = dir_missing.write("m-00001-of-00002.gguf", &s0);
    assert!(matches!(
        GgufFile::open(&p_missing),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Bad filenames.
    let dir_bad = SplitTempDir::new("badname");
    for bad in [
        "m.gguf",
        "m-00001-of-00002.GGUF",
        "m-0001-of-0002.gguf",
        "m-00001-of-000002.gguf",
        "-00001-of-00002.gguf",
        "m-00000-of-00002.gguf",
        "m-00003-of-00002.gguf",
        "m-00001-of-00003.gguf",
        "m-00002-of-00002.gguf",
    ] {
        let p = dir_bad.write(bad, &s0);
        assert!(
            matches!(GgufFile::open(&p), Err(crate::GgufError::InvalidSplit(_))),
            "expected InvalidSplit for {bad}"
        );
    }

    // Mismatched split.count.
    let dir_cnt = SplitTempDir::new("count");
    let p_cnt = dir_cnt.write("m-00001-of-00002.gguf", &s0);
    dir_cnt.write(
        "m-00002-of-00002.gguf",
        &build_split_shard_bytes(1, 3, 2, None, None, &[("b", &[2.0])]),
    );
    assert!(matches!(
        GgufFile::open(&p_cnt),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Wrong split.no in sibling.
    let dir_no = SplitTempDir::new("wrongno");
    let p_no = dir_no.write("m-00001-of-00002.gguf", &s0);
    dir_no.write(
        "m-00002-of-00002.gguf",
        &build_split_shard_bytes(0, 2, 2, None, None, &[("b", &[2.0])]),
    );
    assert!(matches!(
        GgufFile::open(&p_no),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Missing split.tensors.count when split.count > 1.
    let dir_notc = SplitTempDir::new("notc");
    let mut b_notc = GgufBuilder::new()
        .kv_u32("split.no", 0)
        .kv_u32("split.count", 2);
    b_notc.add_f32_tensor("a", &[1], &[1.0]);
    let p_notc = dir_notc.write("m-00001-of-00002.gguf", &b_notc.build());
    dir_notc.write("m-00002-of-00002.gguf", &s1);
    assert!(matches!(
        GgufFile::open(&p_notc),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Mismatched split.tensors.count across shards.
    let dir_tc = SplitTempDir::new("tc");
    let p_tc = dir_tc.write("m-00001-of-00002.gguf", &s0);
    dir_tc.write(
        "m-00002-of-00002.gguf",
        &build_split_shard_bytes(1, 2, 3, None, None, &[("b", &[2.0])]),
    );
    assert!(matches!(
        GgufFile::open(&p_tc),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Merged tensor count != split.tensors.count.
    let dir_sum = SplitTempDir::new("sum");
    let p_sum = dir_sum.write(
        "m-00001-of-00002.gguf",
        &build_split_shard_bytes(0, 2, 3, None, None, &[("a", &[1.0])]),
    );
    dir_sum.write(
        "m-00002-of-00002.gguf",
        &build_split_shard_bytes(1, 2, 3, None, None, &[("b", &[2.0])]),
    );
    assert!(matches!(
        GgufFile::open(&p_sum),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Duplicate tensor across shards.
    let dir_dup = SplitTempDir::new("dup");
    let p_dup = dir_dup.write("m-00001-of-00002.gguf", &s0);
    dir_dup.write(
        "m-00002-of-00002.gguf",
        &build_split_shard_bytes(1, 2, 2, None, None, &[("a", &[2.0])]),
    );
    assert!(matches!(
        GgufFile::open(&p_dup),
        Err(crate::GgufError::DuplicateTensor(ref name)) if name == "a"
    ));

    // Duplicate split metadata key cannot overwrite split.count=2 with split.count=1.
    let mut b_dup_kv = GgufBuilder::new()
        .kv_u32("split.count", 2)
        .kv_u32("split.count", 1);
    b_dup_kv.add_f32_tensor("a", &[1], &[1.0]);
    assert!(matches!(
        GgufFile::from_bytes(b_dup_kv.build()),
        Err(crate::GgufError::InvalidSplit(_))
    ));

    // Overlapping and unaligned tensor offsets must be rejected.
    let build_with_offsets = |offsets: &[(&str, u64)], payload_len: usize| -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&crate::gguf::GGUF_MAGIC);
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(offsets.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        for &(name, off) in offsets {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&off.to_le_bytes());
        }
        let rem = b.len() % crate::GGUF_DEFAULT_ALIGNMENT;
        if rem != 0 {
            b.resize(b.len() + (crate::GGUF_DEFAULT_ALIGNMENT - rem), 0);
        }
        b.resize(b.len() + payload_len, 0);
        b
    };
    assert!(matches!(
        GgufFile::from_bytes(build_with_offsets(&[("a", 0), ("b", 0)], 32)),
        Err(crate::GgufError::InvalidTensorShape { .. })
    ));
    assert!(matches!(
        GgufFile::from_bytes(build_with_offsets(&[("a", 1)], 32)),
        Err(crate::GgufError::InvalidTensorShape { .. })
    ));

    // Sanity check single-file fingerprint matches pre-split formula (no split marker mixed).
    let mut b_fp = GgufBuilder::new().kv_str("general.name", "fp-check");
    b_fp.add_f32_tensor("w", &[4], &[1.0, 2.0, 3.0, 4.0]);
    let g_fp = GgufFile::from_bytes(b_fp.build()).unwrap();
    let expected = {
        let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
        let mut h1: u64 = 0x9e37_79b9_7f4a_7c15;
        let mix_bytes = |h0: &mut u64, h1: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h0 ^= b as u64;
                *h0 = h0.wrapping_mul(0x0000_0100_0000_01B3);
                *h1 = h1.rotate_left(7) ^ (b as u64);
                *h1 = h1.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            }
        };
        let mix_u64 = |h0: &mut u64, h1: &mut u64, v: u64| {
            mix_bytes(h0, h1, &v.to_le_bytes());
        };
        mix_bytes(&mut h0, &mut h1, b"LPK1_FINGERPRINT_V2");
        mix_u64(&mut h0, &mut h1, g_fp.file_len() as u64);
        mix_u64(&mut h0, &mut h1, g_fp.version() as u64);
        mix_u64(&mut h0, &mut h1, g_fp.alignment() as u64);
        mix_u64(&mut h0, &mut h1, g_fp.data_offset() as u64);
        mix_u64(&mut h0, &mut h1, g_fp.tensors().len() as u64);
        mix_bytes(&mut h0, &mut h1, b"general.name");
        mix_bytes(&mut h0, &mut h1, b"fp-check");
        let t = &g_fp.tensors()[0];
        mix_bytes(&mut h0, &mut h1, t.name.as_bytes());
        mix_u64(&mut h0, &mut h1, t.ndims as u64);
        for d in t.dims {
            mix_u64(&mut h0, &mut h1, d);
        }
        mix_u64(&mut h0, &mut h1, t.ggml_type as u32 as u64);
        mix_u64(&mut h0, &mut h1, t.byte_offset);
        mix_u64(&mut h0, &mut h1, t.byte_size as u64);
        mix_bytes(&mut h0, &mut h1, g_fp.gguf_data_slice());
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&h0.to_le_bytes());
        out[8..16].copy_from_slice(&h1.to_le_bytes());
        out
    };
    assert_eq!(LoopyPack::fingerprint_gguf(&g_fp), expected);
    assert_eq!(single.len(), g_single.file_len());
}
