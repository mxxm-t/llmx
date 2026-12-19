// llmx_q4_k_tile8_gfx906: the 8-bit Q4_K prompt tile of the gfx906 kernel set, 64 outputs by 16 rows a group of 64 threads over the whole inner dimension, its sums folded into the output once.
// Kept by hand from a HIP compile; its generic twin llmx_q4_k_tile8 (gpu/kernels/int16.gpu) gives the same bits, which tests/backend_rocm.cpp holds, and q4k_tile8_gfx906() in backend_core.hpp its launch conditions (docs/src/backends-rocm.md).
	.amdgcn_target "amdgcn-amd-amdhsa--gfx906:xnack-"
	.amdhsa_code_object_version 6
	.text
	.protected	llmx_q4_k_tile8_gfx906                    ; -- Begin function llmx_q4_k_tile8_gfx906
	.globl	llmx_q4_k_tile8_gfx906
	.p2align	8
	.type	llmx_q4_k_tile8_gfx906,@function
llmx_q4_k_tile8_gfx906:                                   ; @llmx_q4_k_tile8_gfx906
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_load_dwordx2 s[16:17], s[4:5], 0x20
	s_load_dword s20, s[4:5], 0x28
	s_load_dwordx2 s[22:23], s[4:5], 0x2c
	s_load_dwordx4 s[24:27], s[4:5], 0x34
	s_waitcnt lgkmcnt(0)
	s_lshl_b32 s0, s6, 6
	s_sub_u32 s1, s22, s0
	v_cmp_gt_u32_e32 vcc, s1, v0
	s_and_b64 exec, exec, vcc
	s_lshl_b32 s2, s7, 4
	s_sub_u32 s3, s23, 16
	s_min_u32 s3, s2, s3
	s_cmp_eq_u32 s27, 0
	s_cbranch_scc1 .Lnoadd
	s_mul_i32 s2, s3, s22
	s_lshl_b32 s1, s6, 6
	s_add_u32 s2, s2, s1
	s_lshl_b32 s2, s2, 2
	s_add_u32 s0, s16, s2
	s_addc_u32 s1, s17, 0
	s_lshl_b32 s2, s22, 2
	v_lshlrev_b32_e32 v2, 2, v0
	global_load_dword v58, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v59, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v60, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v61, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v62, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v63, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v64, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v65, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v66, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v67, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v68, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v69, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v70, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v71, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v72, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v73, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	s_waitcnt vmcnt(0)
	s_branch .Lyd
.Lnoadd:
	v_mov_b32_e32 v58, s26
	v_mov_b32_e32 v59, s26
	v_mov_b32_e32 v60, s26
	v_mov_b32_e32 v61, s26
	v_mov_b32_e32 v62, s26
	v_mov_b32_e32 v63, s26
	v_mov_b32_e32 v64, s26
	v_mov_b32_e32 v65, s26
	v_mov_b32_e32 v66, s26
	v_mov_b32_e32 v67, s26
	v_mov_b32_e32 v68, s26
	v_mov_b32_e32 v69, s26
	v_mov_b32_e32 v70, s26
	v_mov_b32_e32 v71, s26
	v_mov_b32_e32 v72, s26
	v_mov_b32_e32 v73, s26
.Lyd:
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_mul_u32_u24_e32 v1, s24, v0
	s_lshl_b32 s0, s6, 6
	s_mul_i32 s0, s0, s24
	s_add_u32 s94, s8, s0
	s_addc_u32 s95, s9, 0
	s_lshl_b32 s0, s3, 5
	s_add_u32 s88, s10, s0
	s_addc_u32 s89, s11, 0
	s_lshl_b32 s0, s3, 2
	s_add_u32 s90, s12, s0
	s_addc_u32 s91, s13, 0
	s_add_u32 s92, s14, s0
	s_addc_u32 s93, s15, 0
	s_lshl_b32 s96, s25, 5
	s_lshl_b32 s97, s25, 2
	s_mov_b32 s100, s20
	global_load_dwordx4 v[36:39], v1, s[94:95]
	global_load_dwordx4 v[8:11], v1, s[94:95] offset:16
	global_load_dwordx4 v[12:15], v1, s[94:95] offset:32
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	s_waitcnt lgkmcnt(0)
.Lsb:
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v32, v36
	v_mov_b32_e32 v33, v37
	v_mov_b32_e32 v34, v38
	v_mov_b32_e32 v35, v39
	v_cvt_f32_f16_e32 v6, v32
	v_lshrrev_b32_e32 v4, 16, v32
	v_cvt_f32_f16_e32 v7, v4
	v_and_b32_e32 v16, 0xf0f0f0f, v8
	v_and_b32_e32 v17, 0xf0f0f0f, v9
	v_and_b32_e32 v18, 0xf0f0f0f, v10
	v_and_b32_e32 v19, 0xf0f0f0f, v11
	v_and_b32_e32 v20, 0xf0f0f0f, v12
	v_and_b32_e32 v21, 0xf0f0f0f, v13
	v_and_b32_e32 v22, 0xf0f0f0f, v14
	v_and_b32_e32 v23, 0xf0f0f0f, v15
	v_lshrrev_b32_e32 v24, 4, v8
	v_lshrrev_b32_e32 v25, 4, v9
	v_lshrrev_b32_e32 v26, 4, v10
	v_lshrrev_b32_e32 v27, 4, v11
	v_lshrrev_b32_e32 v28, 4, v12
	v_lshrrev_b32_e32 v29, 4, v13
	v_lshrrev_b32_e32 v30, 4, v14
	v_lshrrev_b32_e32 v31, 4, v15
	v_and_b32_e32 v24, 0xf0f0f0f, v24
	v_and_b32_e32 v25, 0xf0f0f0f, v25
	v_and_b32_e32 v26, 0xf0f0f0f, v26
	v_and_b32_e32 v27, 0xf0f0f0f, v27
	v_and_b32_e32 v28, 0xf0f0f0f, v28
	v_and_b32_e32 v29, 0xf0f0f0f, v29
	v_and_b32_e32 v30, 0xf0f0f0f, v30
	v_and_b32_e32 v31, 0xf0f0f0f, v31
	global_load_dwordx4 v[8:11], v1, s[94:95] offset:48
	global_load_dwordx4 v[12:15], v1, s[94:95] offset:64
	v_bfe_u32 v4, v33, 0, 6
	v_bfe_u32 v5, v34, 0, 6
	v_cvt_f32_u32_e32 v4, v4
	v_cvt_f32_u32_e32 v5, v5
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	v_bfe_u32 v4, v33, 8, 6
	v_bfe_u32 v5, v34, 8, 6
	v_cvt_f32_u32_e32 v4, v4
	v_cvt_f32_u32_e32 v5, v5
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v16, 0xf0f0f0f, v8
	v_and_b32_e32 v17, 0xf0f0f0f, v9
	v_and_b32_e32 v18, 0xf0f0f0f, v10
	v_and_b32_e32 v19, 0xf0f0f0f, v11
	v_and_b32_e32 v20, 0xf0f0f0f, v12
	v_and_b32_e32 v21, 0xf0f0f0f, v13
	v_and_b32_e32 v22, 0xf0f0f0f, v14
	v_and_b32_e32 v23, 0xf0f0f0f, v15
	v_lshrrev_b32_e32 v24, 4, v8
	v_lshrrev_b32_e32 v25, 4, v9
	v_lshrrev_b32_e32 v26, 4, v10
	v_lshrrev_b32_e32 v27, 4, v11
	v_lshrrev_b32_e32 v28, 4, v12
	v_lshrrev_b32_e32 v29, 4, v13
	v_lshrrev_b32_e32 v30, 4, v14
	v_lshrrev_b32_e32 v31, 4, v15
	v_and_b32_e32 v24, 0xf0f0f0f, v24
	v_and_b32_e32 v25, 0xf0f0f0f, v25
	v_and_b32_e32 v26, 0xf0f0f0f, v26
	v_and_b32_e32 v27, 0xf0f0f0f, v27
	v_and_b32_e32 v28, 0xf0f0f0f, v28
	v_and_b32_e32 v29, 0xf0f0f0f, v29
	v_and_b32_e32 v30, 0xf0f0f0f, v30
	v_and_b32_e32 v31, 0xf0f0f0f, v31
	global_load_dwordx4 v[8:11], v1, s[94:95] offset:80
	global_load_dwordx4 v[12:15], v1, s[94:95] offset:96
	v_bfe_u32 v4, v33, 16, 6
	v_bfe_u32 v5, v34, 16, 6
	v_cvt_f32_u32_e32 v4, v4
	v_cvt_f32_u32_e32 v5, v5
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	v_bfe_u32 v4, v33, 24, 6
	v_bfe_u32 v5, v34, 24, 6
	v_cvt_f32_u32_e32 v4, v4
	v_cvt_f32_u32_e32 v5, v5
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v16, 0xf0f0f0f, v8
	v_and_b32_e32 v17, 0xf0f0f0f, v9
	v_and_b32_e32 v18, 0xf0f0f0f, v10
	v_and_b32_e32 v19, 0xf0f0f0f, v11
	v_and_b32_e32 v20, 0xf0f0f0f, v12
	v_and_b32_e32 v21, 0xf0f0f0f, v13
	v_and_b32_e32 v22, 0xf0f0f0f, v14
	v_and_b32_e32 v23, 0xf0f0f0f, v15
	v_lshrrev_b32_e32 v24, 4, v8
	v_lshrrev_b32_e32 v25, 4, v9
	v_lshrrev_b32_e32 v26, 4, v10
	v_lshrrev_b32_e32 v27, 4, v11
	v_lshrrev_b32_e32 v28, 4, v12
	v_lshrrev_b32_e32 v29, 4, v13
	v_lshrrev_b32_e32 v30, 4, v14
	v_lshrrev_b32_e32 v31, 4, v15
	v_and_b32_e32 v24, 0xf0f0f0f, v24
	v_and_b32_e32 v25, 0xf0f0f0f, v25
	v_and_b32_e32 v26, 0xf0f0f0f, v26
	v_and_b32_e32 v27, 0xf0f0f0f, v27
	v_and_b32_e32 v28, 0xf0f0f0f, v28
	v_and_b32_e32 v29, 0xf0f0f0f, v29
	v_and_b32_e32 v30, 0xf0f0f0f, v30
	v_and_b32_e32 v31, 0xf0f0f0f, v31
	global_load_dwordx4 v[8:11], v1, s[94:95] offset:112
	global_load_dwordx4 v[12:15], v1, s[94:95] offset:128
	v_bfe_u32 v4, v35, 0, 4
	v_bfe_u32 v5, v33, 6, 2
	v_lshl_or_b32 v4, v5, 4, v4
	v_bfe_u32 v5, v35, 4, 4
	v_bfe_u32 v3, v34, 6, 2
	v_lshl_or_b32 v5, v3, 4, v5
	v_cvt_f32_u32_e32 v4, v4
	v_cvt_f32_u32_e32 v5, v5
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	v_bfe_u32 v4, v35, 8, 4
	v_bfe_u32 v5, v33, 14, 2
	v_lshl_or_b32 v4, v5, 4, v4
	v_bfe_u32 v5, v35, 12, 4
	v_bfe_u32 v3, v34, 14, 2
	v_lshl_or_b32 v5, v3, 4, v5
	v_cvt_f32_u32_e32 v4, v4
	v_cvt_f32_u32_e32 v5, v5
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v16, 0xf0f0f0f, v8
	v_and_b32_e32 v17, 0xf0f0f0f, v9
	v_and_b32_e32 v18, 0xf0f0f0f, v10
	v_and_b32_e32 v19, 0xf0f0f0f, v11
	v_and_b32_e32 v20, 0xf0f0f0f, v12
	v_and_b32_e32 v21, 0xf0f0f0f, v13
	v_and_b32_e32 v22, 0xf0f0f0f, v14
	v_and_b32_e32 v23, 0xf0f0f0f, v15
	v_lshrrev_b32_e32 v24, 4, v8
	v_lshrrev_b32_e32 v25, 4, v9
	v_lshrrev_b32_e32 v26, 4, v10
	v_lshrrev_b32_e32 v27, 4, v11
	v_lshrrev_b32_e32 v28, 4, v12
	v_lshrrev_b32_e32 v29, 4, v13
	v_lshrrev_b32_e32 v30, 4, v14
	v_lshrrev_b32_e32 v31, 4, v15
	v_and_b32_e32 v24, 0xf0f0f0f, v24
	v_and_b32_e32 v25, 0xf0f0f0f, v25
	v_and_b32_e32 v26, 0xf0f0f0f, v26
	v_and_b32_e32 v27, 0xf0f0f0f, v27
	v_and_b32_e32 v28, 0xf0f0f0f, v28
	v_and_b32_e32 v29, 0xf0f0f0f, v29
	v_and_b32_e32 v30, 0xf0f0f0f, v30
	v_and_b32_e32 v31, 0xf0f0f0f, v31
	s_cmp_eq_u32 s100, 1
	s_cselect_b32 s0, 0, 0x90
	s_add_u32 s0, s94, s0
	s_addc_u32 s1, s95, 0
	global_load_dwordx4 v[36:39], v1, s[0:1]
	global_load_dwordx4 v[8:11], v1, s[0:1] offset:16
	global_load_dwordx4 v[12:15], v1, s[0:1] offset:32
	v_bfe_u32 v4, v35, 16, 4
	v_bfe_u32 v5, v33, 22, 2
	v_lshl_or_b32 v4, v5, 4, v4
	v_bfe_u32 v5, v35, 20, 4
	v_bfe_u32 v3, v34, 22, 2
	v_lshl_or_b32 v5, v3, 4, v5
	v_cvt_f32_u32_e32 v4, v4
	v_cvt_f32_u32_e32 v5, v5
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	v_bfe_u32 v4, v35, 24, 4
	v_bfe_u32 v5, v33, 30, 2
	v_lshl_or_b32 v4, v5, 4, v4
	v_bfe_u32 v5, v35, 28, 4
	v_bfe_u32 v3, v34, 30, 2
	v_lshl_or_b32 v5, v3, 4, v5
	v_cvt_f32_u32_e32 v4, v4
	v_cvt_f32_u32_e32 v5, v5
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s100, 1
	s_cselect_b32 s2, 0, s96
	s_cselect_b32 s3, 0, s97
	s_add_u32 s88, s88, s2
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s3
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s3
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	s_add_u32 s94, s94, 0x90
	s_addc_u32 s95, s95, 0
	s_sub_u32 s100, s100, 1
	s_cmp_lg_u32 s100, 0
	s_cbranch_scc1 .Lsb
	v_add_f32_e32 v58, v58, v42
	v_add_f32_e32 v59, v59, v43
	v_add_f32_e32 v60, v60, v44
	v_add_f32_e32 v61, v61, v45
	v_add_f32_e32 v62, v62, v46
	v_add_f32_e32 v63, v63, v47
	v_add_f32_e32 v64, v64, v48
	v_add_f32_e32 v65, v65, v49
	v_add_f32_e32 v66, v66, v50
	v_add_f32_e32 v67, v67, v51
	v_add_f32_e32 v68, v68, v52
	v_add_f32_e32 v69, v69, v53
	v_add_f32_e32 v70, v70, v54
	v_add_f32_e32 v71, v71, v55
	v_add_f32_e32 v72, v72, v56
	v_add_f32_e32 v73, v73, v57
.Lend:
	s_waitcnt vmcnt(0) lgkmcnt(0)
	s_load_dwordx2 s[16:17], s[4:5], 0x20
	s_load_dwordx2 s[22:23], s[4:5], 0x2c
	s_waitcnt lgkmcnt(0)
	s_lshl_b32 s2, s7, 4
	s_sub_u32 s3, s23, 16
	s_min_u32 s3, s2, s3
	s_sub_u32 s20, s2, s3
	s_mul_i32 s2, s3, s22
	s_lshl_b32 s1, s6, 6
	s_add_u32 s2, s2, s1
	s_lshl_b32 s2, s2, 2
	s_add_u32 s0, s16, s2
	s_addc_u32 s1, s17, 0
	s_lshl_b32 s21, s22, 2
	v_lshlrev_b32_e32 v2, 2, v0
	s_cmp_gt_u32 s20, 0
	s_cbranch_scc1 .Ls0
	global_store_dword v2, v58, s[0:1]
.Ls0:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 1
	s_cbranch_scc1 .Ls1
	global_store_dword v2, v59, s[0:1]
.Ls1:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 2
	s_cbranch_scc1 .Ls2
	global_store_dword v2, v60, s[0:1]
.Ls2:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 3
	s_cbranch_scc1 .Ls3
	global_store_dword v2, v61, s[0:1]
.Ls3:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 4
	s_cbranch_scc1 .Ls4
	global_store_dword v2, v62, s[0:1]
.Ls4:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 5
	s_cbranch_scc1 .Ls5
	global_store_dword v2, v63, s[0:1]
.Ls5:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 6
	s_cbranch_scc1 .Ls6
	global_store_dword v2, v64, s[0:1]
.Ls6:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 7
	s_cbranch_scc1 .Ls7
	global_store_dword v2, v65, s[0:1]
.Ls7:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 8
	s_cbranch_scc1 .Ls8
	global_store_dword v2, v66, s[0:1]
.Ls8:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 9
	s_cbranch_scc1 .Ls9
	global_store_dword v2, v67, s[0:1]
.Ls9:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 10
	s_cbranch_scc1 .Ls10
	global_store_dword v2, v68, s[0:1]
.Ls10:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 11
	s_cbranch_scc1 .Ls11
	global_store_dword v2, v69, s[0:1]
.Ls11:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 12
	s_cbranch_scc1 .Ls12
	global_store_dword v2, v70, s[0:1]
.Ls12:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 13
	s_cbranch_scc1 .Ls13
	global_store_dword v2, v71, s[0:1]
.Ls13:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 14
	s_cbranch_scc1 .Ls14
	global_store_dword v2, v72, s[0:1]
.Ls14:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 15
	s_cbranch_scc1 .Ls15
	global_store_dword v2, v73, s[0:1]
.Ls15:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel llmx_q4_k_tile8_gfx906
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 68
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 74
		.amdhsa_next_free_sgpr 101
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lfunc_end0:
	.size	llmx_q4_k_tile8_gfx906, .Lfunc_end0-llmx_q4_k_tile8_gfx906
                                        ; -- End function
	.set llmx_q4_k_tile8_gfx906.num_vgpr, 74
	.set llmx_q4_k_tile8_gfx906.num_agpr, 0
	.set llmx_q4_k_tile8_gfx906.numbered_sgpr, 102
	.set llmx_q4_k_tile8_gfx906.num_named_barrier, 0
	.set llmx_q4_k_tile8_gfx906.private_seg_size, 0
	.set llmx_q4_k_tile8_gfx906.uses_vcc, 1
	.set llmx_q4_k_tile8_gfx906.uses_flat_scratch, 0
	.set llmx_q4_k_tile8_gfx906.has_dyn_sized_stack, 0
	.set llmx_q4_k_tile8_gfx906.has_recursion, 0
	.set llmx_q4_k_tile8_gfx906.has_indirect_call, 0
// llmx_q4_kt_tile8_gfx906: llmx_q4_k_tile8_gfx906 over a repacked matrix's lt8 records (docs/src/backends-gpu.md, Q4_K repack), written from its text with its loop, dot order, folds and stores.
// Its generic twin llmx_q4_kt_tile8 (gpu/kernels/int16_q4k_tiles.h) gives the same bits, and the fourth 32-bit argument is the tile stride, superblocks * 1184.
	.protected	llmx_q4_kt_tile8_gfx906                    ; -- Begin function llmx_q4_kt_tile8_gfx906
	.globl	llmx_q4_kt_tile8_gfx906
	.p2align	8
	.type	llmx_q4_kt_tile8_gfx906,@function
llmx_q4_kt_tile8_gfx906:                                   ; @llmx_q4_kt_tile8_gfx906
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_load_dwordx2 s[16:17], s[4:5], 0x20
	s_load_dword s20, s[4:5], 0x28
	s_load_dwordx2 s[22:23], s[4:5], 0x2c
	s_load_dwordx4 s[24:27], s[4:5], 0x34
	s_waitcnt lgkmcnt(0)
	s_lshl_b32 s0, s6, 6
	s_sub_u32 s1, s22, s0
	v_cmp_gt_u32_e32 vcc, s1, v0
	s_and_b64 exec, exec, vcc
	s_lshl_b32 s2, s7, 4
	s_sub_u32 s3, s23, 16
	s_min_u32 s3, s2, s3
	s_cmp_eq_u32 s27, 0
	s_cbranch_scc1 .Lkt_noadd
	s_mul_i32 s2, s3, s22
	s_lshl_b32 s1, s6, 6
	s_add_u32 s2, s2, s1
	s_lshl_b32 s2, s2, 2
	s_add_u32 s0, s16, s2
	s_addc_u32 s1, s17, 0
	s_lshl_b32 s2, s22, 2
	v_lshlrev_b32_e32 v2, 2, v0
	global_load_dword v58, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v59, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v60, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v61, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v62, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v63, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v64, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v65, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v66, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v67, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v68, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v69, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v70, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v71, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v72, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	global_load_dword v73, v2, s[0:1]
	s_add_u32 s0, s0, s2
	s_addc_u32 s1, s1, 0
	s_waitcnt vmcnt(0)
	s_branch .Lkt_yd
.Lkt_noadd:
	v_mov_b32_e32 v58, s26
	v_mov_b32_e32 v59, s26
	v_mov_b32_e32 v60, s26
	v_mov_b32_e32 v61, s26
	v_mov_b32_e32 v62, s26
	v_mov_b32_e32 v63, s26
	v_mov_b32_e32 v64, s26
	v_mov_b32_e32 v65, s26
	v_mov_b32_e32 v66, s26
	v_mov_b32_e32 v67, s26
	v_mov_b32_e32 v68, s26
	v_mov_b32_e32 v69, s26
	v_mov_b32_e32 v70, s26
	v_mov_b32_e32 v71, s26
	v_mov_b32_e32 v72, s26
	v_mov_b32_e32 v73, s26
.Lkt_yd:
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	v_mov_b32_e32 v56, 0
	v_mov_b32_e32 v57, 0
	v_lshrrev_b32_e32 v1, 3, v0
	v_mul_u32_u24_e32 v1, s24, v1
	v_and_b32_e32 v4, 7, v0
	v_mul_u32_u24_e32 v4, 0x94, v4
	v_add_u32_e32 v1, v1, v4
	s_lshl_b32 s0, s6, 3
	s_mul_i32 s0, s0, s24
	s_add_u32 s94, s8, s0
	s_addc_u32 s95, s9, 0
	s_lshl_b32 s0, s3, 5
	s_add_u32 s88, s10, s0
	s_addc_u32 s89, s11, 0
	s_lshl_b32 s0, s3, 2
	s_add_u32 s90, s12, s0
	s_addc_u32 s91, s13, 0
	s_add_u32 s92, s14, s0
	s_addc_u32 s93, s15, 0
	s_lshl_b32 s96, s25, 5
	s_lshl_b32 s97, s25, 2
	s_mov_b32 s100, s20
	global_load_dword v74, v1, s[94:95]
	global_load_dwordx4 v[36:39], v1, s[94:95] offset:4
	global_load_dwordx4 v[8:11], v1, s[94:95] offset:20
	global_load_dwordx4 v[12:15], v1, s[94:95] offset:36
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	s_waitcnt lgkmcnt(0)
.Lkt_sb:
	s_waitcnt vmcnt(0)
	v_mov_b32_e32 v32, v36
	v_mov_b32_e32 v33, v37
	v_mov_b32_e32 v34, v38
	v_mov_b32_e32 v35, v39
	v_cvt_f32_f16_e32 v6, v74
	v_lshrrev_b32_e32 v4, 16, v74
	v_cvt_f32_f16_e32 v7, v4
	v_and_b32_e32 v16, 0xf0f0f0f, v8
	v_and_b32_e32 v17, 0xf0f0f0f, v9
	v_and_b32_e32 v18, 0xf0f0f0f, v10
	v_and_b32_e32 v19, 0xf0f0f0f, v11
	v_and_b32_e32 v20, 0xf0f0f0f, v12
	v_and_b32_e32 v21, 0xf0f0f0f, v13
	v_and_b32_e32 v22, 0xf0f0f0f, v14
	v_and_b32_e32 v23, 0xf0f0f0f, v15
	v_lshrrev_b32_e32 v24, 4, v8
	v_lshrrev_b32_e32 v25, 4, v9
	v_lshrrev_b32_e32 v26, 4, v10
	v_lshrrev_b32_e32 v27, 4, v11
	v_lshrrev_b32_e32 v28, 4, v12
	v_lshrrev_b32_e32 v29, 4, v13
	v_lshrrev_b32_e32 v30, 4, v14
	v_lshrrev_b32_e32 v31, 4, v15
	v_and_b32_e32 v24, 0xf0f0f0f, v24
	v_and_b32_e32 v25, 0xf0f0f0f, v25
	v_and_b32_e32 v26, 0xf0f0f0f, v26
	v_and_b32_e32 v27, 0xf0f0f0f, v27
	v_and_b32_e32 v28, 0xf0f0f0f, v28
	v_and_b32_e32 v29, 0xf0f0f0f, v29
	v_and_b32_e32 v30, 0xf0f0f0f, v30
	v_and_b32_e32 v31, 0xf0f0f0f, v31
	global_load_dwordx4 v[8:11], v1, s[94:95] offset:52
	global_load_dwordx4 v[12:15], v1, s[94:95] offset:68
	v_cvt_f32_ubyte0_e32 v4, v32
	v_cvt_f32_ubyte2_e32 v5, v32
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	v_cvt_f32_ubyte1_e32 v4, v32
	v_cvt_f32_ubyte3_e32 v5, v32
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v16, 0xf0f0f0f, v8
	v_and_b32_e32 v17, 0xf0f0f0f, v9
	v_and_b32_e32 v18, 0xf0f0f0f, v10
	v_and_b32_e32 v19, 0xf0f0f0f, v11
	v_and_b32_e32 v20, 0xf0f0f0f, v12
	v_and_b32_e32 v21, 0xf0f0f0f, v13
	v_and_b32_e32 v22, 0xf0f0f0f, v14
	v_and_b32_e32 v23, 0xf0f0f0f, v15
	v_lshrrev_b32_e32 v24, 4, v8
	v_lshrrev_b32_e32 v25, 4, v9
	v_lshrrev_b32_e32 v26, 4, v10
	v_lshrrev_b32_e32 v27, 4, v11
	v_lshrrev_b32_e32 v28, 4, v12
	v_lshrrev_b32_e32 v29, 4, v13
	v_lshrrev_b32_e32 v30, 4, v14
	v_lshrrev_b32_e32 v31, 4, v15
	v_and_b32_e32 v24, 0xf0f0f0f, v24
	v_and_b32_e32 v25, 0xf0f0f0f, v25
	v_and_b32_e32 v26, 0xf0f0f0f, v26
	v_and_b32_e32 v27, 0xf0f0f0f, v27
	v_and_b32_e32 v28, 0xf0f0f0f, v28
	v_and_b32_e32 v29, 0xf0f0f0f, v29
	v_and_b32_e32 v30, 0xf0f0f0f, v30
	v_and_b32_e32 v31, 0xf0f0f0f, v31
	global_load_dwordx4 v[8:11], v1, s[94:95] offset:84
	global_load_dwordx4 v[12:15], v1, s[94:95] offset:100
	v_cvt_f32_ubyte0_e32 v4, v33
	v_cvt_f32_ubyte2_e32 v5, v33
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	v_cvt_f32_ubyte1_e32 v4, v33
	v_cvt_f32_ubyte3_e32 v5, v33
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v16, 0xf0f0f0f, v8
	v_and_b32_e32 v17, 0xf0f0f0f, v9
	v_and_b32_e32 v18, 0xf0f0f0f, v10
	v_and_b32_e32 v19, 0xf0f0f0f, v11
	v_and_b32_e32 v20, 0xf0f0f0f, v12
	v_and_b32_e32 v21, 0xf0f0f0f, v13
	v_and_b32_e32 v22, 0xf0f0f0f, v14
	v_and_b32_e32 v23, 0xf0f0f0f, v15
	v_lshrrev_b32_e32 v24, 4, v8
	v_lshrrev_b32_e32 v25, 4, v9
	v_lshrrev_b32_e32 v26, 4, v10
	v_lshrrev_b32_e32 v27, 4, v11
	v_lshrrev_b32_e32 v28, 4, v12
	v_lshrrev_b32_e32 v29, 4, v13
	v_lshrrev_b32_e32 v30, 4, v14
	v_lshrrev_b32_e32 v31, 4, v15
	v_and_b32_e32 v24, 0xf0f0f0f, v24
	v_and_b32_e32 v25, 0xf0f0f0f, v25
	v_and_b32_e32 v26, 0xf0f0f0f, v26
	v_and_b32_e32 v27, 0xf0f0f0f, v27
	v_and_b32_e32 v28, 0xf0f0f0f, v28
	v_and_b32_e32 v29, 0xf0f0f0f, v29
	v_and_b32_e32 v30, 0xf0f0f0f, v30
	v_and_b32_e32 v31, 0xf0f0f0f, v31
	global_load_dwordx4 v[8:11], v1, s[94:95] offset:116
	global_load_dwordx4 v[12:15], v1, s[94:95] offset:132
	v_cvt_f32_ubyte0_e32 v4, v34
	v_cvt_f32_ubyte2_e32 v5, v34
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	v_cvt_f32_ubyte1_e32 v4, v34
	v_cvt_f32_ubyte3_e32 v5, v34
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	s_waitcnt vmcnt(0)
	v_and_b32_e32 v16, 0xf0f0f0f, v8
	v_and_b32_e32 v17, 0xf0f0f0f, v9
	v_and_b32_e32 v18, 0xf0f0f0f, v10
	v_and_b32_e32 v19, 0xf0f0f0f, v11
	v_and_b32_e32 v20, 0xf0f0f0f, v12
	v_and_b32_e32 v21, 0xf0f0f0f, v13
	v_and_b32_e32 v22, 0xf0f0f0f, v14
	v_and_b32_e32 v23, 0xf0f0f0f, v15
	v_lshrrev_b32_e32 v24, 4, v8
	v_lshrrev_b32_e32 v25, 4, v9
	v_lshrrev_b32_e32 v26, 4, v10
	v_lshrrev_b32_e32 v27, 4, v11
	v_lshrrev_b32_e32 v28, 4, v12
	v_lshrrev_b32_e32 v29, 4, v13
	v_lshrrev_b32_e32 v30, 4, v14
	v_lshrrev_b32_e32 v31, 4, v15
	v_and_b32_e32 v24, 0xf0f0f0f, v24
	v_and_b32_e32 v25, 0xf0f0f0f, v25
	v_and_b32_e32 v26, 0xf0f0f0f, v26
	v_and_b32_e32 v27, 0xf0f0f0f, v27
	v_and_b32_e32 v28, 0xf0f0f0f, v28
	v_and_b32_e32 v29, 0xf0f0f0f, v29
	v_and_b32_e32 v30, 0xf0f0f0f, v30
	v_and_b32_e32 v31, 0xf0f0f0f, v31
	s_cmp_eq_u32 s100, 1
	s_cselect_b32 s0, 0, 0x4a0
	s_add_u32 s0, s94, s0
	s_addc_u32 s1, s95, 0
	global_load_dword v74, v1, s[0:1]
	global_load_dwordx4 v[36:39], v1, s[0:1] offset:4
	global_load_dwordx4 v[8:11], v1, s[0:1] offset:20
	global_load_dwordx4 v[12:15], v1, s[0:1] offset:36
	v_cvt_f32_ubyte0_e32 v4, v35
	v_cvt_f32_ubyte2_e32 v5, v35
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v16, s8, 0
	v_dot4_i32_i8 v3, v17, s9, v3
	v_dot4_i32_i8 v3, v18, s10, v3
	v_dot4_i32_i8 v3, v19, s11, v3
	v_dot4_i32_i8 v3, v20, s12, v3
	v_dot4_i32_i8 v3, v21, s13, v3
	v_dot4_i32_i8 v3, v22, s14, v3
	v_dot4_i32_i8 v3, v23, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v16, s16, 0
	v_dot4_i32_i8 v3, v17, s17, v3
	v_dot4_i32_i8 v3, v18, s18, v3
	v_dot4_i32_i8 v3, v19, s19, v3
	v_dot4_i32_i8 v3, v20, s20, v3
	v_dot4_i32_i8 v3, v21, s21, v3
	v_dot4_i32_i8 v3, v22, s22, v3
	v_dot4_i32_i8 v3, v23, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v16, s24, 0
	v_dot4_i32_i8 v3, v17, s25, v3
	v_dot4_i32_i8 v3, v18, s26, v3
	v_dot4_i32_i8 v3, v19, s27, v3
	v_dot4_i32_i8 v3, v20, s28, v3
	v_dot4_i32_i8 v3, v21, s29, v3
	v_dot4_i32_i8 v3, v22, s30, v3
	v_dot4_i32_i8 v3, v23, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v16, s32, 0
	v_dot4_i32_i8 v3, v17, s33, v3
	v_dot4_i32_i8 v3, v18, s34, v3
	v_dot4_i32_i8 v3, v19, s35, v3
	v_dot4_i32_i8 v3, v20, s36, v3
	v_dot4_i32_i8 v3, v21, s37, v3
	v_dot4_i32_i8 v3, v22, s38, v3
	v_dot4_i32_i8 v3, v23, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_add_u32 s88, s88, s96
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s97
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s97
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v16, s48, 0
	v_dot4_i32_i8 v3, v17, s49, v3
	v_dot4_i32_i8 v3, v18, s50, v3
	v_dot4_i32_i8 v3, v19, s51, v3
	v_dot4_i32_i8 v3, v20, s52, v3
	v_dot4_i32_i8 v3, v21, s53, v3
	v_dot4_i32_i8 v3, v22, s54, v3
	v_dot4_i32_i8 v3, v23, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v16, s56, 0
	v_dot4_i32_i8 v3, v17, s57, v3
	v_dot4_i32_i8 v3, v18, s58, v3
	v_dot4_i32_i8 v3, v19, s59, v3
	v_dot4_i32_i8 v3, v20, s60, v3
	v_dot4_i32_i8 v3, v21, s61, v3
	v_dot4_i32_i8 v3, v22, s62, v3
	v_dot4_i32_i8 v3, v23, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v16, s64, 0
	v_dot4_i32_i8 v3, v17, s65, v3
	v_dot4_i32_i8 v3, v18, s66, v3
	v_dot4_i32_i8 v3, v19, s67, v3
	v_dot4_i32_i8 v3, v20, s68, v3
	v_dot4_i32_i8 v3, v21, s69, v3
	v_dot4_i32_i8 v3, v22, s70, v3
	v_dot4_i32_i8 v3, v23, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v16, s72, 0
	v_dot4_i32_i8 v3, v17, s73, v3
	v_dot4_i32_i8 v3, v18, s74, v3
	v_dot4_i32_i8 v3, v19, s75, v3
	v_dot4_i32_i8 v3, v20, s76, v3
	v_dot4_i32_i8 v3, v21, s77, v3
	v_dot4_i32_i8 v3, v22, s78, v3
	v_dot4_i32_i8 v3, v23, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	v_cvt_f32_ubyte1_e32 v4, v35
	v_cvt_f32_ubyte3_e32 v5, v35
	v_mul_f32_e32 v40, v6, v4
	v_mul_f32_e32 v41, v7, v5
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	s_load_dwordx4 s[84:87], s[92:93], 0x10
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v42, s40, v4, v42
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v43, s41, v4, v43
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v44, s42, v4, v44
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v45, s43, v4, v45
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	s_load_dwordx4 s[44:47], s[92:93], 0x20
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v46, s80, v4, v46
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v47, s81, v4, v47
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v48, s82, v4, v48
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v49, s83, v4, v49
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	s_load_dwordx4 s[84:87], s[92:93], 0x30
	v_dot4_i32_i8 v3, v24, s8, 0
	v_dot4_i32_i8 v3, v25, s9, v3
	v_dot4_i32_i8 v3, v26, s10, v3
	v_dot4_i32_i8 v3, v27, s11, v3
	v_dot4_i32_i8 v3, v28, s12, v3
	v_dot4_i32_i8 v3, v29, s13, v3
	v_dot4_i32_i8 v3, v30, s14, v3
	v_dot4_i32_i8 v3, v31, s15, v3
	s_sext_i32_i16 s2, s44
	s_ashr_i32 s3, s44, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v50, s40, v4, v50
	v_dot4_i32_i8 v3, v24, s16, 0
	v_dot4_i32_i8 v3, v25, s17, v3
	v_dot4_i32_i8 v3, v26, s18, v3
	v_dot4_i32_i8 v3, v27, s19, v3
	v_dot4_i32_i8 v3, v28, s20, v3
	v_dot4_i32_i8 v3, v29, s21, v3
	v_dot4_i32_i8 v3, v30, s22, v3
	v_dot4_i32_i8 v3, v31, s23, v3
	s_sext_i32_i16 s2, s45
	s_ashr_i32 s3, s45, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v51, s41, v4, v51
	v_dot4_i32_i8 v3, v24, s24, 0
	v_dot4_i32_i8 v3, v25, s25, v3
	v_dot4_i32_i8 v3, v26, s26, v3
	v_dot4_i32_i8 v3, v27, s27, v3
	v_dot4_i32_i8 v3, v28, s28, v3
	v_dot4_i32_i8 v3, v29, s29, v3
	v_dot4_i32_i8 v3, v30, s30, v3
	v_dot4_i32_i8 v3, v31, s31, v3
	s_sext_i32_i16 s2, s46
	s_ashr_i32 s3, s46, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v52, s42, v4, v52
	v_dot4_i32_i8 v3, v24, s32, 0
	v_dot4_i32_i8 v3, v25, s33, v3
	v_dot4_i32_i8 v3, v26, s34, v3
	v_dot4_i32_i8 v3, v27, s35, v3
	v_dot4_i32_i8 v3, v28, s36, v3
	v_dot4_i32_i8 v3, v29, s37, v3
	v_dot4_i32_i8 v3, v30, s38, v3
	v_dot4_i32_i8 v3, v31, s39, v3
	s_sext_i32_i16 s2, s47
	s_ashr_i32 s3, s47, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v53, s43, v4, v53
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s100, 1
	s_cselect_b32 s2, 0, s96
	s_cselect_b32 s3, 0, s97
	s_add_u32 s88, s88, s2
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s3
	s_addc_u32 s91, s91, 0
	s_add_u32 s92, s92, s3
	s_addc_u32 s93, s93, 0
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	s_load_dwordx4 s[44:47], s[92:93], 0x0
	v_dot4_i32_i8 v3, v24, s48, 0
	v_dot4_i32_i8 v3, v25, s49, v3
	v_dot4_i32_i8 v3, v26, s50, v3
	v_dot4_i32_i8 v3, v27, s51, v3
	v_dot4_i32_i8 v3, v28, s52, v3
	v_dot4_i32_i8 v3, v29, s53, v3
	v_dot4_i32_i8 v3, v30, s54, v3
	v_dot4_i32_i8 v3, v31, s55, v3
	s_sext_i32_i16 s2, s84
	s_ashr_i32 s3, s84, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v54, s80, v4, v54
	v_dot4_i32_i8 v3, v24, s56, 0
	v_dot4_i32_i8 v3, v25, s57, v3
	v_dot4_i32_i8 v3, v26, s58, v3
	v_dot4_i32_i8 v3, v27, s59, v3
	v_dot4_i32_i8 v3, v28, s60, v3
	v_dot4_i32_i8 v3, v29, s61, v3
	v_dot4_i32_i8 v3, v30, s62, v3
	v_dot4_i32_i8 v3, v31, s63, v3
	s_sext_i32_i16 s2, s85
	s_ashr_i32 s3, s85, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v55, s81, v4, v55
	v_dot4_i32_i8 v3, v24, s64, 0
	v_dot4_i32_i8 v3, v25, s65, v3
	v_dot4_i32_i8 v3, v26, s66, v3
	v_dot4_i32_i8 v3, v27, s67, v3
	v_dot4_i32_i8 v3, v28, s68, v3
	v_dot4_i32_i8 v3, v29, s69, v3
	v_dot4_i32_i8 v3, v30, s70, v3
	v_dot4_i32_i8 v3, v31, s71, v3
	s_sext_i32_i16 s2, s86
	s_ashr_i32 s3, s86, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v56, s82, v4, v56
	v_dot4_i32_i8 v3, v24, s72, 0
	v_dot4_i32_i8 v3, v25, s73, v3
	v_dot4_i32_i8 v3, v26, s74, v3
	v_dot4_i32_i8 v3, v27, s75, v3
	v_dot4_i32_i8 v3, v28, s76, v3
	v_dot4_i32_i8 v3, v29, s77, v3
	v_dot4_i32_i8 v3, v30, s78, v3
	v_dot4_i32_i8 v3, v31, s79, v3
	s_sext_i32_i16 s2, s87
	s_ashr_i32 s3, s87, 16
	s_add_i32 s2, s2, s3
	v_cvt_f32_i32_e32 v4, v3
	v_cvt_f32_i32_e32 v5, s2
	v_mul_f32_e32 v5, v41, v5
	v_fma_f32 v4, v40, v4, -v5
	v_fma_f32 v57, s83, v4, v57
	s_waitcnt lgkmcnt(0)
	s_add_u32 s94, s94, 0x4a0
	s_addc_u32 s95, s95, 0
	s_sub_u32 s100, s100, 1
	s_cmp_lg_u32 s100, 0
	s_cbranch_scc1 .Lkt_sb
	v_add_f32_e32 v58, v58, v42
	v_add_f32_e32 v59, v59, v43
	v_add_f32_e32 v60, v60, v44
	v_add_f32_e32 v61, v61, v45
	v_add_f32_e32 v62, v62, v46
	v_add_f32_e32 v63, v63, v47
	v_add_f32_e32 v64, v64, v48
	v_add_f32_e32 v65, v65, v49
	v_add_f32_e32 v66, v66, v50
	v_add_f32_e32 v67, v67, v51
	v_add_f32_e32 v68, v68, v52
	v_add_f32_e32 v69, v69, v53
	v_add_f32_e32 v70, v70, v54
	v_add_f32_e32 v71, v71, v55
	v_add_f32_e32 v72, v72, v56
	v_add_f32_e32 v73, v73, v57
.Lkt_end:
	s_waitcnt vmcnt(0) lgkmcnt(0)
	s_load_dwordx2 s[16:17], s[4:5], 0x20
	s_load_dwordx2 s[22:23], s[4:5], 0x2c
	s_waitcnt lgkmcnt(0)
	s_lshl_b32 s2, s7, 4
	s_sub_u32 s3, s23, 16
	s_min_u32 s3, s2, s3
	s_sub_u32 s20, s2, s3
	s_mul_i32 s2, s3, s22
	s_lshl_b32 s1, s6, 6
	s_add_u32 s2, s2, s1
	s_lshl_b32 s2, s2, 2
	s_add_u32 s0, s16, s2
	s_addc_u32 s1, s17, 0
	s_lshl_b32 s21, s22, 2
	v_lshlrev_b32_e32 v2, 2, v0
	s_cmp_gt_u32 s20, 0
	s_cbranch_scc1 .Lkt_s0
	global_store_dword v2, v58, s[0:1]
.Lkt_s0:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 1
	s_cbranch_scc1 .Lkt_s1
	global_store_dword v2, v59, s[0:1]
.Lkt_s1:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 2
	s_cbranch_scc1 .Lkt_s2
	global_store_dword v2, v60, s[0:1]
.Lkt_s2:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 3
	s_cbranch_scc1 .Lkt_s3
	global_store_dword v2, v61, s[0:1]
.Lkt_s3:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 4
	s_cbranch_scc1 .Lkt_s4
	global_store_dword v2, v62, s[0:1]
.Lkt_s4:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 5
	s_cbranch_scc1 .Lkt_s5
	global_store_dword v2, v63, s[0:1]
.Lkt_s5:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 6
	s_cbranch_scc1 .Lkt_s6
	global_store_dword v2, v64, s[0:1]
.Lkt_s6:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 7
	s_cbranch_scc1 .Lkt_s7
	global_store_dword v2, v65, s[0:1]
.Lkt_s7:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 8
	s_cbranch_scc1 .Lkt_s8
	global_store_dword v2, v66, s[0:1]
.Lkt_s8:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 9
	s_cbranch_scc1 .Lkt_s9
	global_store_dword v2, v67, s[0:1]
.Lkt_s9:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 10
	s_cbranch_scc1 .Lkt_s10
	global_store_dword v2, v68, s[0:1]
.Lkt_s10:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 11
	s_cbranch_scc1 .Lkt_s11
	global_store_dword v2, v69, s[0:1]
.Lkt_s11:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 12
	s_cbranch_scc1 .Lkt_s12
	global_store_dword v2, v70, s[0:1]
.Lkt_s12:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 13
	s_cbranch_scc1 .Lkt_s13
	global_store_dword v2, v71, s[0:1]
.Lkt_s13:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 14
	s_cbranch_scc1 .Lkt_s14
	global_store_dword v2, v72, s[0:1]
.Lkt_s14:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_cmp_gt_u32 s20, 15
	s_cbranch_scc1 .Lkt_s15
	global_store_dword v2, v73, s[0:1]
.Lkt_s15:
	s_add_u32 s0, s0, s21
	s_addc_u32 s1, s1, 0
	s_endpgm
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel llmx_q4_kt_tile8_gfx906
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 68
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 75
		.amdhsa_next_free_sgpr 101
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
.Lkt_func_end0:
	.size	llmx_q4_kt_tile8_gfx906, .Lkt_func_end0-llmx_q4_kt_tile8_gfx906
                                        ; -- End function
	.set llmx_q4_kt_tile8_gfx906.num_vgpr, 75
	.set llmx_q4_kt_tile8_gfx906.num_agpr, 0
	.set llmx_q4_kt_tile8_gfx906.numbered_sgpr, 102
	.set llmx_q4_kt_tile8_gfx906.num_named_barrier, 0
	.set llmx_q4_kt_tile8_gfx906.private_seg_size, 0
	.set llmx_q4_kt_tile8_gfx906.uses_vcc, 1
	.set llmx_q4_kt_tile8_gfx906.uses_flat_scratch, 0
	.set llmx_q4_kt_tile8_gfx906.has_dyn_sized_stack, 0
	.set llmx_q4_kt_tile8_gfx906.has_recursion, 0
	.set llmx_q4_kt_tile8_gfx906.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.section	.AMDGPU.csdata,"",@progbits

	.section	".note.GNU-stack","",@progbits
// llmx_q8_0_tile8_gfx906: 1-wave (64-thread), zero-LDS, zero-barrier, zero-scratch Q8_0 prompt tile (128 outputs x 16 rows) over kCopyQ8T packed tiles.
	.text
	.protected	llmx_q8_0_tile8_gfx906
	.globl	llmx_q8_0_tile8_gfx906
	.p2align	8
	.type	llmx_q8_0_tile8_gfx906,@function
llmx_q8_0_tile8_gfx906:
	s_load_dwordx8 s[8:15], s[4:5], 0x0
	s_load_dwordx4 s[16:19], s[4:5], 0x20
	s_load_dwordx2 s[20:21], s[4:5], 0x30
	s_load_dword s22, s[4:5], 0x38
	s_waitcnt lgkmcnt(0)
	s_and_b32 s0, s21, 3
	s_cmp_lg_u32 s0, 0
	s_cbranch_scc1 .Lq8_nosw
	s_and_b32 s0, s7, -32
	s_add_u32 s1, s0, 32
	s_cmp_gt_u32 s1, s22
	s_cbranch_scc1 .Lq8_nosw
	s_and_b32 s2, s7, 31
	s_mul_i32 s2, s2, s21
	s_add_u32 s2, s2, s6
	s_lshr_b32 s3, s2, 7
	s_and_b32 s2, s2, 127
	s_lshr_b32 s4, s2, 2
	s_add_u32 s7, s0, s4
	s_and_b32 s2, s2, 3
	s_lshl_b32 s3, s3, 2
	s_add_u32 s6, s3, s2
.Lq8_nosw:
	s_mov_b32 s84, s14
	s_mov_b32 s85, s15
	s_mov_b32 s86, s17
	s_mov_b32 s87, s20
	s_mov_b32 s98, s16
	s_lshl_b32 s96, s19, 5
	s_lshl_b32 s97, s19, 2
	s_lshl_b32 s0, s6, 7
	s_lshl_b32 s2, s7, 4
	s_mov_b32 s99, s2
	s_sub_u32 s3, s18, 16
	s_min_u32 s2, s2, s3
	s_mov_b32 s92, s2
	s_mov_b32 s93, s0
	s_lshl_b32 s3, s6, 1
	s_mul_i32 s4, s3, s16
	s_mul_hi_u32 s5, s3, s16
	s_mov_b32 s1, 2176
	s_mul_i32 s3, s4, s1
	s_mul_hi_u32 s0, s4, s1
	s_mul_i32 s5, s5, s1
	s_add_u32 s0, s0, s5
	s_add_u32 s94, s8, s3
	s_addc_u32 s95, s9, s0
	s_mul_i32 s3, s16, s1
	s_mul_hi_u32 s4, s16, s1
	s_add_u32 s44, s94, s3
	s_addc_u32 s45, s95, s4
	v_lshlrev_b32_e32 v1, 1, v0
	v_lshlrev_b32_e32 v2, 4, v0
	s_lshl_b32 s3, s2, 5
	s_lshr_b32 s4, s2, 27
	s_add_u32 s88, s10, s3
	s_addc_u32 s89, s11, s4
	s_lshl_b32 s3, s2, 2
	s_lshr_b32 s4, s2, 30
	s_add_u32 s90, s12, s3
	s_addc_u32 s91, s13, s4
	v_mov_b32_e32 v24, 0
	v_mov_b32_e32 v25, 0
	v_mov_b32_e32 v26, 0
	v_mov_b32_e32 v27, 0
	v_mov_b32_e32 v28, 0
	v_mov_b32_e32 v29, 0
	v_mov_b32_e32 v30, 0
	v_mov_b32_e32 v31, 0
	v_mov_b32_e32 v32, 0
	v_mov_b32_e32 v33, 0
	v_mov_b32_e32 v34, 0
	v_mov_b32_e32 v35, 0
	v_mov_b32_e32 v36, 0
	v_mov_b32_e32 v37, 0
	v_mov_b32_e32 v38, 0
	v_mov_b32_e32 v39, 0
	v_mov_b32_e32 v40, 0
	v_mov_b32_e32 v41, 0
	v_mov_b32_e32 v42, 0
	v_mov_b32_e32 v43, 0
	v_mov_b32_e32 v44, 0
	v_mov_b32_e32 v45, 0
	v_mov_b32_e32 v46, 0
	v_mov_b32_e32 v47, 0
	v_mov_b32_e32 v48, 0
	v_mov_b32_e32 v49, 0
	v_mov_b32_e32 v50, 0
	v_mov_b32_e32 v51, 0
	v_mov_b32_e32 v52, 0
	v_mov_b32_e32 v53, 0
	v_mov_b32_e32 v54, 0
	v_mov_b32_e32 v55, 0
	global_load_ushort v14, v1, s[94:95]
	global_load_dwordx4 v[6:9], v2, s[94:95] offset:128
	global_load_dwordx4 v[10:13], v2, s[94:95] offset:1152
	global_load_ushort v23, v1, s[44:45]
	global_load_dwordx4 v[15:18], v2, s[44:45] offset:128
	global_load_dwordx4 v[19:22], v2, s[44:45] offset:1152
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
.Lq8_kloop:
	s_waitcnt vmcnt(0)
	v_cvt_f32_f16_e32 v3, v14
	v_cvt_f32_f16_e32 v4, v23
	s_sub_u32 s98, s98, 1
	s_cmp_lg_u32 s98, 0
	s_cselect_b32 s46, 2176, 0
	s_add_u32 s94, s94, s46
	s_addc_u32 s95, s95, 0
	s_add_u32 s44, s44, s46
	s_addc_u32 s45, s45, 0
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	global_load_ushort v72, v1, s[94:95]
	global_load_dwordx4 v[64:67], v2, s[94:95] offset:128
	v_mul_f32_e32 v60, s40, v3
	v_mul_f32_e32 v61, s41, v3
	v_mul_f32_e32 v62, s40, v4
	v_mul_f32_e32 v63, s41, v4
	v_dot4_i32_i8 v56, v6, s8, 0
	v_dot4_i32_i8 v57, v6, s16, 0
	v_dot4_i32_i8 v58, v15, s8, 0
	v_dot4_i32_i8 v59, v15, s16, 0
	v_dot4_i32_i8 v56, v7, s9, v56
	v_dot4_i32_i8 v57, v7, s17, v57
	v_dot4_i32_i8 v58, v16, s9, v58
	v_dot4_i32_i8 v59, v16, s17, v59
	v_dot4_i32_i8 v56, v8, s10, v56
	v_dot4_i32_i8 v57, v8, s18, v57
	v_dot4_i32_i8 v58, v17, s10, v58
	v_dot4_i32_i8 v59, v17, s18, v59
	v_dot4_i32_i8 v56, v9, s11, v56
	v_dot4_i32_i8 v57, v9, s19, v57
	v_dot4_i32_i8 v58, v18, s11, v58
	v_dot4_i32_i8 v59, v18, s19, v59
	v_dot4_i32_i8 v56, v10, s12, v56
	v_dot4_i32_i8 v57, v10, s20, v57
	v_dot4_i32_i8 v58, v19, s12, v58
	v_dot4_i32_i8 v59, v19, s20, v59
	v_dot4_i32_i8 v56, v11, s13, v56
	v_dot4_i32_i8 v57, v11, s21, v57
	v_dot4_i32_i8 v58, v20, s13, v58
	v_dot4_i32_i8 v59, v20, s21, v59
	v_dot4_i32_i8 v56, v12, s14, v56
	v_dot4_i32_i8 v57, v12, s22, v57
	v_dot4_i32_i8 v58, v21, s14, v58
	v_dot4_i32_i8 v59, v21, s22, v59
	v_dot4_i32_i8 v56, v13, s15, v56
	v_dot4_i32_i8 v57, v13, s23, v57
	v_dot4_i32_i8 v58, v22, s15, v58
	v_dot4_i32_i8 v59, v22, s23, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v24, v60, v56
	v_fmac_f32_e32 v25, v61, v57
	v_fmac_f32_e32 v40, v62, v58
	v_fmac_f32_e32 v41, v63, v59
	v_mul_f32_e32 v60, s42, v3
	v_mul_f32_e32 v61, s43, v3
	v_mul_f32_e32 v62, s42, v4
	v_mul_f32_e32 v63, s43, v4
	v_dot4_i32_i8 v56, v6, s24, 0
	v_dot4_i32_i8 v57, v6, s32, 0
	v_dot4_i32_i8 v58, v15, s24, 0
	v_dot4_i32_i8 v59, v15, s32, 0
	v_dot4_i32_i8 v56, v7, s25, v56
	v_dot4_i32_i8 v57, v7, s33, v57
	v_dot4_i32_i8 v58, v16, s25, v58
	v_dot4_i32_i8 v59, v16, s33, v59
	v_dot4_i32_i8 v56, v8, s26, v56
	v_dot4_i32_i8 v57, v8, s34, v57
	v_dot4_i32_i8 v58, v17, s26, v58
	v_dot4_i32_i8 v59, v17, s34, v59
	v_dot4_i32_i8 v56, v9, s27, v56
	v_dot4_i32_i8 v57, v9, s35, v57
	v_dot4_i32_i8 v58, v18, s27, v58
	v_dot4_i32_i8 v59, v18, s35, v59
	v_dot4_i32_i8 v56, v10, s28, v56
	v_dot4_i32_i8 v57, v10, s36, v57
	v_dot4_i32_i8 v58, v19, s28, v58
	v_dot4_i32_i8 v59, v19, s36, v59
	v_dot4_i32_i8 v56, v11, s29, v56
	v_dot4_i32_i8 v57, v11, s37, v57
	v_dot4_i32_i8 v58, v20, s29, v58
	v_dot4_i32_i8 v59, v20, s37, v59
	v_dot4_i32_i8 v56, v12, s30, v56
	v_dot4_i32_i8 v57, v12, s38, v57
	v_dot4_i32_i8 v58, v21, s30, v58
	v_dot4_i32_i8 v59, v21, s38, v59
	v_dot4_i32_i8 v56, v13, s31, v56
	v_dot4_i32_i8 v57, v13, s39, v57
	v_dot4_i32_i8 v58, v22, s31, v58
	v_dot4_i32_i8 v59, v22, s39, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v26, v60, v56
	v_fmac_f32_e32 v27, v61, v57
	v_fmac_f32_e32 v42, v62, v58
	v_fmac_f32_e32 v43, v63, v59
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	global_load_dwordx4 v[68:71], v2, s[94:95] offset:1152
	global_load_ushort v81, v1, s[44:45]
	v_mul_f32_e32 v60, s80, v3
	v_mul_f32_e32 v61, s81, v3
	v_mul_f32_e32 v62, s80, v4
	v_mul_f32_e32 v63, s81, v4
	v_dot4_i32_i8 v56, v6, s48, 0
	v_dot4_i32_i8 v57, v6, s56, 0
	v_dot4_i32_i8 v58, v15, s48, 0
	v_dot4_i32_i8 v59, v15, s56, 0
	v_dot4_i32_i8 v56, v7, s49, v56
	v_dot4_i32_i8 v57, v7, s57, v57
	v_dot4_i32_i8 v58, v16, s49, v58
	v_dot4_i32_i8 v59, v16, s57, v59
	v_dot4_i32_i8 v56, v8, s50, v56
	v_dot4_i32_i8 v57, v8, s58, v57
	v_dot4_i32_i8 v58, v17, s50, v58
	v_dot4_i32_i8 v59, v17, s58, v59
	v_dot4_i32_i8 v56, v9, s51, v56
	v_dot4_i32_i8 v57, v9, s59, v57
	v_dot4_i32_i8 v58, v18, s51, v58
	v_dot4_i32_i8 v59, v18, s59, v59
	v_dot4_i32_i8 v56, v10, s52, v56
	v_dot4_i32_i8 v57, v10, s60, v57
	v_dot4_i32_i8 v58, v19, s52, v58
	v_dot4_i32_i8 v59, v19, s60, v59
	v_dot4_i32_i8 v56, v11, s53, v56
	v_dot4_i32_i8 v57, v11, s61, v57
	v_dot4_i32_i8 v58, v20, s53, v58
	v_dot4_i32_i8 v59, v20, s61, v59
	v_dot4_i32_i8 v56, v12, s54, v56
	v_dot4_i32_i8 v57, v12, s62, v57
	v_dot4_i32_i8 v58, v21, s54, v58
	v_dot4_i32_i8 v59, v21, s62, v59
	v_dot4_i32_i8 v56, v13, s55, v56
	v_dot4_i32_i8 v57, v13, s63, v57
	v_dot4_i32_i8 v58, v22, s55, v58
	v_dot4_i32_i8 v59, v22, s63, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v28, v60, v56
	v_fmac_f32_e32 v29, v61, v57
	v_fmac_f32_e32 v44, v62, v58
	v_fmac_f32_e32 v45, v63, v59
	v_mul_f32_e32 v60, s82, v3
	v_mul_f32_e32 v61, s83, v3
	v_mul_f32_e32 v62, s82, v4
	v_mul_f32_e32 v63, s83, v4
	v_dot4_i32_i8 v56, v6, s64, 0
	v_dot4_i32_i8 v57, v6, s72, 0
	v_dot4_i32_i8 v58, v15, s64, 0
	v_dot4_i32_i8 v59, v15, s72, 0
	v_dot4_i32_i8 v56, v7, s65, v56
	v_dot4_i32_i8 v57, v7, s73, v57
	v_dot4_i32_i8 v58, v16, s65, v58
	v_dot4_i32_i8 v59, v16, s73, v59
	v_dot4_i32_i8 v56, v8, s66, v56
	v_dot4_i32_i8 v57, v8, s74, v57
	v_dot4_i32_i8 v58, v17, s66, v58
	v_dot4_i32_i8 v59, v17, s74, v59
	v_dot4_i32_i8 v56, v9, s67, v56
	v_dot4_i32_i8 v57, v9, s75, v57
	v_dot4_i32_i8 v58, v18, s67, v58
	v_dot4_i32_i8 v59, v18, s75, v59
	v_dot4_i32_i8 v56, v10, s68, v56
	v_dot4_i32_i8 v57, v10, s76, v57
	v_dot4_i32_i8 v58, v19, s68, v58
	v_dot4_i32_i8 v59, v19, s76, v59
	v_dot4_i32_i8 v56, v11, s69, v56
	v_dot4_i32_i8 v57, v11, s77, v57
	v_dot4_i32_i8 v58, v20, s69, v58
	v_dot4_i32_i8 v59, v20, s77, v59
	v_dot4_i32_i8 v56, v12, s70, v56
	v_dot4_i32_i8 v57, v12, s78, v57
	v_dot4_i32_i8 v58, v21, s70, v58
	v_dot4_i32_i8 v59, v21, s78, v59
	v_dot4_i32_i8 v56, v13, s71, v56
	v_dot4_i32_i8 v57, v13, s79, v57
	v_dot4_i32_i8 v58, v22, s71, v58
	v_dot4_i32_i8 v59, v22, s79, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v30, v60, v56
	v_fmac_f32_e32 v31, v61, v57
	v_fmac_f32_e32 v46, v62, v58
	v_fmac_f32_e32 v47, v63, v59
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	global_load_dwordx4 v[73:76], v2, s[44:45] offset:128
	global_load_dwordx4 v[77:80], v2, s[44:45] offset:1152
	v_mul_f32_e32 v60, s40, v3
	v_mul_f32_e32 v61, s41, v3
	v_mul_f32_e32 v62, s40, v4
	v_mul_f32_e32 v63, s41, v4
	v_dot4_i32_i8 v56, v6, s8, 0
	v_dot4_i32_i8 v57, v6, s16, 0
	v_dot4_i32_i8 v58, v15, s8, 0
	v_dot4_i32_i8 v59, v15, s16, 0
	v_dot4_i32_i8 v56, v7, s9, v56
	v_dot4_i32_i8 v57, v7, s17, v57
	v_dot4_i32_i8 v58, v16, s9, v58
	v_dot4_i32_i8 v59, v16, s17, v59
	v_dot4_i32_i8 v56, v8, s10, v56
	v_dot4_i32_i8 v57, v8, s18, v57
	v_dot4_i32_i8 v58, v17, s10, v58
	v_dot4_i32_i8 v59, v17, s18, v59
	v_dot4_i32_i8 v56, v9, s11, v56
	v_dot4_i32_i8 v57, v9, s19, v57
	v_dot4_i32_i8 v58, v18, s11, v58
	v_dot4_i32_i8 v59, v18, s19, v59
	v_dot4_i32_i8 v56, v10, s12, v56
	v_dot4_i32_i8 v57, v10, s20, v57
	v_dot4_i32_i8 v58, v19, s12, v58
	v_dot4_i32_i8 v59, v19, s20, v59
	v_dot4_i32_i8 v56, v11, s13, v56
	v_dot4_i32_i8 v57, v11, s21, v57
	v_dot4_i32_i8 v58, v20, s13, v58
	v_dot4_i32_i8 v59, v20, s21, v59
	v_dot4_i32_i8 v56, v12, s14, v56
	v_dot4_i32_i8 v57, v12, s22, v57
	v_dot4_i32_i8 v58, v21, s14, v58
	v_dot4_i32_i8 v59, v21, s22, v59
	v_dot4_i32_i8 v56, v13, s15, v56
	v_dot4_i32_i8 v57, v13, s23, v57
	v_dot4_i32_i8 v58, v22, s15, v58
	v_dot4_i32_i8 v59, v22, s23, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v32, v60, v56
	v_fmac_f32_e32 v33, v61, v57
	v_fmac_f32_e32 v48, v62, v58
	v_fmac_f32_e32 v49, v63, v59
	v_mul_f32_e32 v60, s42, v3
	v_mul_f32_e32 v61, s43, v3
	v_mul_f32_e32 v62, s42, v4
	v_mul_f32_e32 v63, s43, v4
	v_dot4_i32_i8 v56, v6, s24, 0
	v_dot4_i32_i8 v57, v6, s32, 0
	v_dot4_i32_i8 v58, v15, s24, 0
	v_dot4_i32_i8 v59, v15, s32, 0
	v_dot4_i32_i8 v56, v7, s25, v56
	v_dot4_i32_i8 v57, v7, s33, v57
	v_dot4_i32_i8 v58, v16, s25, v58
	v_dot4_i32_i8 v59, v16, s33, v59
	v_dot4_i32_i8 v56, v8, s26, v56
	v_dot4_i32_i8 v57, v8, s34, v57
	v_dot4_i32_i8 v58, v17, s26, v58
	v_dot4_i32_i8 v59, v17, s34, v59
	v_dot4_i32_i8 v56, v9, s27, v56
	v_dot4_i32_i8 v57, v9, s35, v57
	v_dot4_i32_i8 v58, v18, s27, v58
	v_dot4_i32_i8 v59, v18, s35, v59
	v_dot4_i32_i8 v56, v10, s28, v56
	v_dot4_i32_i8 v57, v10, s36, v57
	v_dot4_i32_i8 v58, v19, s28, v58
	v_dot4_i32_i8 v59, v19, s36, v59
	v_dot4_i32_i8 v56, v11, s29, v56
	v_dot4_i32_i8 v57, v11, s37, v57
	v_dot4_i32_i8 v58, v20, s29, v58
	v_dot4_i32_i8 v59, v20, s37, v59
	v_dot4_i32_i8 v56, v12, s30, v56
	v_dot4_i32_i8 v57, v12, s38, v57
	v_dot4_i32_i8 v58, v21, s30, v58
	v_dot4_i32_i8 v59, v21, s38, v59
	v_dot4_i32_i8 v56, v13, s31, v56
	v_dot4_i32_i8 v57, v13, s39, v57
	v_dot4_i32_i8 v58, v22, s31, v58
	v_dot4_i32_i8 v59, v22, s39, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v34, v60, v56
	v_fmac_f32_e32 v35, v61, v57
	v_fmac_f32_e32 v50, v62, v58
	v_fmac_f32_e32 v51, v63, v59
	s_cmp_lg_u32 s98, 0
	s_cselect_b32 s46, s96, 0
	s_cselect_b32 s47, s97, 0
	s_add_u32 s88, s88, s46
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s47
	s_addc_u32 s91, s91, 0
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	v_mul_f32_e32 v60, s80, v3
	v_mul_f32_e32 v61, s81, v3
	v_mul_f32_e32 v62, s80, v4
	v_mul_f32_e32 v63, s81, v4
	v_dot4_i32_i8 v56, v6, s48, 0
	v_dot4_i32_i8 v57, v6, s56, 0
	v_dot4_i32_i8 v58, v15, s48, 0
	v_dot4_i32_i8 v59, v15, s56, 0
	v_dot4_i32_i8 v56, v7, s49, v56
	v_dot4_i32_i8 v57, v7, s57, v57
	v_dot4_i32_i8 v58, v16, s49, v58
	v_dot4_i32_i8 v59, v16, s57, v59
	v_dot4_i32_i8 v56, v8, s50, v56
	v_dot4_i32_i8 v57, v8, s58, v57
	v_dot4_i32_i8 v58, v17, s50, v58
	v_dot4_i32_i8 v59, v17, s58, v59
	v_dot4_i32_i8 v56, v9, s51, v56
	v_dot4_i32_i8 v57, v9, s59, v57
	v_dot4_i32_i8 v58, v18, s51, v58
	v_dot4_i32_i8 v59, v18, s59, v59
	v_dot4_i32_i8 v56, v10, s52, v56
	v_dot4_i32_i8 v57, v10, s60, v57
	v_dot4_i32_i8 v58, v19, s52, v58
	v_dot4_i32_i8 v59, v19, s60, v59
	v_dot4_i32_i8 v56, v11, s53, v56
	v_dot4_i32_i8 v57, v11, s61, v57
	v_dot4_i32_i8 v58, v20, s53, v58
	v_dot4_i32_i8 v59, v20, s61, v59
	v_dot4_i32_i8 v56, v12, s54, v56
	v_dot4_i32_i8 v57, v12, s62, v57
	v_dot4_i32_i8 v58, v21, s54, v58
	v_dot4_i32_i8 v59, v21, s62, v59
	v_dot4_i32_i8 v56, v13, s55, v56
	v_dot4_i32_i8 v57, v13, s63, v57
	v_dot4_i32_i8 v58, v22, s55, v58
	v_dot4_i32_i8 v59, v22, s63, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v36, v60, v56
	v_fmac_f32_e32 v37, v61, v57
	v_fmac_f32_e32 v52, v62, v58
	v_fmac_f32_e32 v53, v63, v59
	v_mul_f32_e32 v60, s82, v3
	v_mul_f32_e32 v61, s83, v3
	v_mul_f32_e32 v62, s82, v4
	v_mul_f32_e32 v63, s83, v4
	v_dot4_i32_i8 v56, v6, s64, 0
	v_dot4_i32_i8 v57, v6, s72, 0
	v_dot4_i32_i8 v58, v15, s64, 0
	v_dot4_i32_i8 v59, v15, s72, 0
	v_dot4_i32_i8 v56, v7, s65, v56
	v_dot4_i32_i8 v57, v7, s73, v57
	v_dot4_i32_i8 v58, v16, s65, v58
	v_dot4_i32_i8 v59, v16, s73, v59
	v_dot4_i32_i8 v56, v8, s66, v56
	v_dot4_i32_i8 v57, v8, s74, v57
	v_dot4_i32_i8 v58, v17, s66, v58
	v_dot4_i32_i8 v59, v17, s74, v59
	v_dot4_i32_i8 v56, v9, s67, v56
	v_dot4_i32_i8 v57, v9, s75, v57
	v_dot4_i32_i8 v58, v18, s67, v58
	v_dot4_i32_i8 v59, v18, s75, v59
	v_dot4_i32_i8 v56, v10, s68, v56
	v_dot4_i32_i8 v57, v10, s76, v57
	v_dot4_i32_i8 v58, v19, s68, v58
	v_dot4_i32_i8 v59, v19, s76, v59
	v_dot4_i32_i8 v56, v11, s69, v56
	v_dot4_i32_i8 v57, v11, s77, v57
	v_dot4_i32_i8 v58, v20, s69, v58
	v_dot4_i32_i8 v59, v20, s77, v59
	v_dot4_i32_i8 v56, v12, s70, v56
	v_dot4_i32_i8 v57, v12, s78, v57
	v_dot4_i32_i8 v58, v21, s70, v58
	v_dot4_i32_i8 v59, v21, s78, v59
	v_dot4_i32_i8 v56, v13, s71, v56
	v_dot4_i32_i8 v57, v13, s79, v57
	v_dot4_i32_i8 v58, v22, s71, v58
	v_dot4_i32_i8 v59, v22, s79, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v38, v60, v56
	v_fmac_f32_e32 v39, v61, v57
	v_fmac_f32_e32 v54, v62, v58
	v_fmac_f32_e32 v55, v63, v59
	s_cmp_eq_u32 s98, 0
	s_cbranch_scc1 .Lq8_done
	s_waitcnt vmcnt(0)
	v_cvt_f32_f16_e32 v3, v72
	v_cvt_f32_f16_e32 v4, v81
	s_sub_u32 s98, s98, 1
	s_cmp_lg_u32 s98, 0
	s_cselect_b32 s46, 2176, 0
	s_add_u32 s94, s94, s46
	s_addc_u32 s95, s95, 0
	s_add_u32 s44, s44, s46
	s_addc_u32 s45, s45, 0
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x80
	s_load_dwordx16 s[64:79], s[88:89], 0xc0
	s_load_dwordx4 s[80:83], s[90:91], 0x10
	global_load_ushort v14, v1, s[94:95]
	global_load_dwordx4 v[6:9], v2, s[94:95] offset:128
	v_mul_f32_e32 v60, s40, v3
	v_mul_f32_e32 v61, s41, v3
	v_mul_f32_e32 v62, s40, v4
	v_mul_f32_e32 v63, s41, v4
	v_dot4_i32_i8 v56, v64, s8, 0
	v_dot4_i32_i8 v57, v64, s16, 0
	v_dot4_i32_i8 v58, v73, s8, 0
	v_dot4_i32_i8 v59, v73, s16, 0
	v_dot4_i32_i8 v56, v65, s9, v56
	v_dot4_i32_i8 v57, v65, s17, v57
	v_dot4_i32_i8 v58, v74, s9, v58
	v_dot4_i32_i8 v59, v74, s17, v59
	v_dot4_i32_i8 v56, v66, s10, v56
	v_dot4_i32_i8 v57, v66, s18, v57
	v_dot4_i32_i8 v58, v75, s10, v58
	v_dot4_i32_i8 v59, v75, s18, v59
	v_dot4_i32_i8 v56, v67, s11, v56
	v_dot4_i32_i8 v57, v67, s19, v57
	v_dot4_i32_i8 v58, v76, s11, v58
	v_dot4_i32_i8 v59, v76, s19, v59
	v_dot4_i32_i8 v56, v68, s12, v56
	v_dot4_i32_i8 v57, v68, s20, v57
	v_dot4_i32_i8 v58, v77, s12, v58
	v_dot4_i32_i8 v59, v77, s20, v59
	v_dot4_i32_i8 v56, v69, s13, v56
	v_dot4_i32_i8 v57, v69, s21, v57
	v_dot4_i32_i8 v58, v78, s13, v58
	v_dot4_i32_i8 v59, v78, s21, v59
	v_dot4_i32_i8 v56, v70, s14, v56
	v_dot4_i32_i8 v57, v70, s22, v57
	v_dot4_i32_i8 v58, v79, s14, v58
	v_dot4_i32_i8 v59, v79, s22, v59
	v_dot4_i32_i8 v56, v71, s15, v56
	v_dot4_i32_i8 v57, v71, s23, v57
	v_dot4_i32_i8 v58, v80, s15, v58
	v_dot4_i32_i8 v59, v80, s23, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v24, v60, v56
	v_fmac_f32_e32 v25, v61, v57
	v_fmac_f32_e32 v40, v62, v58
	v_fmac_f32_e32 v41, v63, v59
	v_mul_f32_e32 v60, s42, v3
	v_mul_f32_e32 v61, s43, v3
	v_mul_f32_e32 v62, s42, v4
	v_mul_f32_e32 v63, s43, v4
	v_dot4_i32_i8 v56, v64, s24, 0
	v_dot4_i32_i8 v57, v64, s32, 0
	v_dot4_i32_i8 v58, v73, s24, 0
	v_dot4_i32_i8 v59, v73, s32, 0
	v_dot4_i32_i8 v56, v65, s25, v56
	v_dot4_i32_i8 v57, v65, s33, v57
	v_dot4_i32_i8 v58, v74, s25, v58
	v_dot4_i32_i8 v59, v74, s33, v59
	v_dot4_i32_i8 v56, v66, s26, v56
	v_dot4_i32_i8 v57, v66, s34, v57
	v_dot4_i32_i8 v58, v75, s26, v58
	v_dot4_i32_i8 v59, v75, s34, v59
	v_dot4_i32_i8 v56, v67, s27, v56
	v_dot4_i32_i8 v57, v67, s35, v57
	v_dot4_i32_i8 v58, v76, s27, v58
	v_dot4_i32_i8 v59, v76, s35, v59
	v_dot4_i32_i8 v56, v68, s28, v56
	v_dot4_i32_i8 v57, v68, s36, v57
	v_dot4_i32_i8 v58, v77, s28, v58
	v_dot4_i32_i8 v59, v77, s36, v59
	v_dot4_i32_i8 v56, v69, s29, v56
	v_dot4_i32_i8 v57, v69, s37, v57
	v_dot4_i32_i8 v58, v78, s29, v58
	v_dot4_i32_i8 v59, v78, s37, v59
	v_dot4_i32_i8 v56, v70, s30, v56
	v_dot4_i32_i8 v57, v70, s38, v57
	v_dot4_i32_i8 v58, v79, s30, v58
	v_dot4_i32_i8 v59, v79, s38, v59
	v_dot4_i32_i8 v56, v71, s31, v56
	v_dot4_i32_i8 v57, v71, s39, v57
	v_dot4_i32_i8 v58, v80, s31, v58
	v_dot4_i32_i8 v59, v80, s39, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v26, v60, v56
	v_fmac_f32_e32 v27, v61, v57
	v_fmac_f32_e32 v42, v62, v58
	v_fmac_f32_e32 v43, v63, v59
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x100
	s_load_dwordx16 s[24:39], s[88:89], 0x140
	s_load_dwordx4 s[40:43], s[90:91], 0x20
	global_load_dwordx4 v[10:13], v2, s[94:95] offset:1152
	global_load_ushort v23, v1, s[44:45]
	v_mul_f32_e32 v60, s80, v3
	v_mul_f32_e32 v61, s81, v3
	v_mul_f32_e32 v62, s80, v4
	v_mul_f32_e32 v63, s81, v4
	v_dot4_i32_i8 v56, v64, s48, 0
	v_dot4_i32_i8 v57, v64, s56, 0
	v_dot4_i32_i8 v58, v73, s48, 0
	v_dot4_i32_i8 v59, v73, s56, 0
	v_dot4_i32_i8 v56, v65, s49, v56
	v_dot4_i32_i8 v57, v65, s57, v57
	v_dot4_i32_i8 v58, v74, s49, v58
	v_dot4_i32_i8 v59, v74, s57, v59
	v_dot4_i32_i8 v56, v66, s50, v56
	v_dot4_i32_i8 v57, v66, s58, v57
	v_dot4_i32_i8 v58, v75, s50, v58
	v_dot4_i32_i8 v59, v75, s58, v59
	v_dot4_i32_i8 v56, v67, s51, v56
	v_dot4_i32_i8 v57, v67, s59, v57
	v_dot4_i32_i8 v58, v76, s51, v58
	v_dot4_i32_i8 v59, v76, s59, v59
	v_dot4_i32_i8 v56, v68, s52, v56
	v_dot4_i32_i8 v57, v68, s60, v57
	v_dot4_i32_i8 v58, v77, s52, v58
	v_dot4_i32_i8 v59, v77, s60, v59
	v_dot4_i32_i8 v56, v69, s53, v56
	v_dot4_i32_i8 v57, v69, s61, v57
	v_dot4_i32_i8 v58, v78, s53, v58
	v_dot4_i32_i8 v59, v78, s61, v59
	v_dot4_i32_i8 v56, v70, s54, v56
	v_dot4_i32_i8 v57, v70, s62, v57
	v_dot4_i32_i8 v58, v79, s54, v58
	v_dot4_i32_i8 v59, v79, s62, v59
	v_dot4_i32_i8 v56, v71, s55, v56
	v_dot4_i32_i8 v57, v71, s63, v57
	v_dot4_i32_i8 v58, v80, s55, v58
	v_dot4_i32_i8 v59, v80, s63, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v28, v60, v56
	v_fmac_f32_e32 v29, v61, v57
	v_fmac_f32_e32 v44, v62, v58
	v_fmac_f32_e32 v45, v63, v59
	v_mul_f32_e32 v60, s82, v3
	v_mul_f32_e32 v61, s83, v3
	v_mul_f32_e32 v62, s82, v4
	v_mul_f32_e32 v63, s83, v4
	v_dot4_i32_i8 v56, v64, s64, 0
	v_dot4_i32_i8 v57, v64, s72, 0
	v_dot4_i32_i8 v58, v73, s64, 0
	v_dot4_i32_i8 v59, v73, s72, 0
	v_dot4_i32_i8 v56, v65, s65, v56
	v_dot4_i32_i8 v57, v65, s73, v57
	v_dot4_i32_i8 v58, v74, s65, v58
	v_dot4_i32_i8 v59, v74, s73, v59
	v_dot4_i32_i8 v56, v66, s66, v56
	v_dot4_i32_i8 v57, v66, s74, v57
	v_dot4_i32_i8 v58, v75, s66, v58
	v_dot4_i32_i8 v59, v75, s74, v59
	v_dot4_i32_i8 v56, v67, s67, v56
	v_dot4_i32_i8 v57, v67, s75, v57
	v_dot4_i32_i8 v58, v76, s67, v58
	v_dot4_i32_i8 v59, v76, s75, v59
	v_dot4_i32_i8 v56, v68, s68, v56
	v_dot4_i32_i8 v57, v68, s76, v57
	v_dot4_i32_i8 v58, v77, s68, v58
	v_dot4_i32_i8 v59, v77, s76, v59
	v_dot4_i32_i8 v56, v69, s69, v56
	v_dot4_i32_i8 v57, v69, s77, v57
	v_dot4_i32_i8 v58, v78, s69, v58
	v_dot4_i32_i8 v59, v78, s77, v59
	v_dot4_i32_i8 v56, v70, s70, v56
	v_dot4_i32_i8 v57, v70, s78, v57
	v_dot4_i32_i8 v58, v79, s70, v58
	v_dot4_i32_i8 v59, v79, s78, v59
	v_dot4_i32_i8 v56, v71, s71, v56
	v_dot4_i32_i8 v57, v71, s79, v57
	v_dot4_i32_i8 v58, v80, s71, v58
	v_dot4_i32_i8 v59, v80, s79, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v30, v60, v56
	v_fmac_f32_e32 v31, v61, v57
	v_fmac_f32_e32 v46, v62, v58
	v_fmac_f32_e32 v47, v63, v59
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[48:63], s[88:89], 0x180
	s_load_dwordx16 s[64:79], s[88:89], 0x1c0
	s_load_dwordx4 s[80:83], s[90:91], 0x30
	global_load_dwordx4 v[15:18], v2, s[44:45] offset:128
	global_load_dwordx4 v[19:22], v2, s[44:45] offset:1152
	v_mul_f32_e32 v60, s40, v3
	v_mul_f32_e32 v61, s41, v3
	v_mul_f32_e32 v62, s40, v4
	v_mul_f32_e32 v63, s41, v4
	v_dot4_i32_i8 v56, v64, s8, 0
	v_dot4_i32_i8 v57, v64, s16, 0
	v_dot4_i32_i8 v58, v73, s8, 0
	v_dot4_i32_i8 v59, v73, s16, 0
	v_dot4_i32_i8 v56, v65, s9, v56
	v_dot4_i32_i8 v57, v65, s17, v57
	v_dot4_i32_i8 v58, v74, s9, v58
	v_dot4_i32_i8 v59, v74, s17, v59
	v_dot4_i32_i8 v56, v66, s10, v56
	v_dot4_i32_i8 v57, v66, s18, v57
	v_dot4_i32_i8 v58, v75, s10, v58
	v_dot4_i32_i8 v59, v75, s18, v59
	v_dot4_i32_i8 v56, v67, s11, v56
	v_dot4_i32_i8 v57, v67, s19, v57
	v_dot4_i32_i8 v58, v76, s11, v58
	v_dot4_i32_i8 v59, v76, s19, v59
	v_dot4_i32_i8 v56, v68, s12, v56
	v_dot4_i32_i8 v57, v68, s20, v57
	v_dot4_i32_i8 v58, v77, s12, v58
	v_dot4_i32_i8 v59, v77, s20, v59
	v_dot4_i32_i8 v56, v69, s13, v56
	v_dot4_i32_i8 v57, v69, s21, v57
	v_dot4_i32_i8 v58, v78, s13, v58
	v_dot4_i32_i8 v59, v78, s21, v59
	v_dot4_i32_i8 v56, v70, s14, v56
	v_dot4_i32_i8 v57, v70, s22, v57
	v_dot4_i32_i8 v58, v79, s14, v58
	v_dot4_i32_i8 v59, v79, s22, v59
	v_dot4_i32_i8 v56, v71, s15, v56
	v_dot4_i32_i8 v57, v71, s23, v57
	v_dot4_i32_i8 v58, v80, s15, v58
	v_dot4_i32_i8 v59, v80, s23, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v32, v60, v56
	v_fmac_f32_e32 v33, v61, v57
	v_fmac_f32_e32 v48, v62, v58
	v_fmac_f32_e32 v49, v63, v59
	v_mul_f32_e32 v60, s42, v3
	v_mul_f32_e32 v61, s43, v3
	v_mul_f32_e32 v62, s42, v4
	v_mul_f32_e32 v63, s43, v4
	v_dot4_i32_i8 v56, v64, s24, 0
	v_dot4_i32_i8 v57, v64, s32, 0
	v_dot4_i32_i8 v58, v73, s24, 0
	v_dot4_i32_i8 v59, v73, s32, 0
	v_dot4_i32_i8 v56, v65, s25, v56
	v_dot4_i32_i8 v57, v65, s33, v57
	v_dot4_i32_i8 v58, v74, s25, v58
	v_dot4_i32_i8 v59, v74, s33, v59
	v_dot4_i32_i8 v56, v66, s26, v56
	v_dot4_i32_i8 v57, v66, s34, v57
	v_dot4_i32_i8 v58, v75, s26, v58
	v_dot4_i32_i8 v59, v75, s34, v59
	v_dot4_i32_i8 v56, v67, s27, v56
	v_dot4_i32_i8 v57, v67, s35, v57
	v_dot4_i32_i8 v58, v76, s27, v58
	v_dot4_i32_i8 v59, v76, s35, v59
	v_dot4_i32_i8 v56, v68, s28, v56
	v_dot4_i32_i8 v57, v68, s36, v57
	v_dot4_i32_i8 v58, v77, s28, v58
	v_dot4_i32_i8 v59, v77, s36, v59
	v_dot4_i32_i8 v56, v69, s29, v56
	v_dot4_i32_i8 v57, v69, s37, v57
	v_dot4_i32_i8 v58, v78, s29, v58
	v_dot4_i32_i8 v59, v78, s37, v59
	v_dot4_i32_i8 v56, v70, s30, v56
	v_dot4_i32_i8 v57, v70, s38, v57
	v_dot4_i32_i8 v58, v79, s30, v58
	v_dot4_i32_i8 v59, v79, s38, v59
	v_dot4_i32_i8 v56, v71, s31, v56
	v_dot4_i32_i8 v57, v71, s39, v57
	v_dot4_i32_i8 v58, v80, s31, v58
	v_dot4_i32_i8 v59, v80, s39, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v34, v60, v56
	v_fmac_f32_e32 v35, v61, v57
	v_fmac_f32_e32 v50, v62, v58
	v_fmac_f32_e32 v51, v63, v59
	s_cmp_lg_u32 s98, 0
	s_cselect_b32 s46, s96, 0
	s_cselect_b32 s47, s97, 0
	s_add_u32 s88, s88, s46
	s_addc_u32 s89, s89, 0
	s_add_u32 s90, s90, s47
	s_addc_u32 s91, s91, 0
	s_waitcnt lgkmcnt(0)
	s_load_dwordx16 s[8:23], s[88:89], 0x0
	s_load_dwordx16 s[24:39], s[88:89], 0x40
	s_load_dwordx4 s[40:43], s[90:91], 0x0
	v_mul_f32_e32 v60, s80, v3
	v_mul_f32_e32 v61, s81, v3
	v_mul_f32_e32 v62, s80, v4
	v_mul_f32_e32 v63, s81, v4
	v_dot4_i32_i8 v56, v64, s48, 0
	v_dot4_i32_i8 v57, v64, s56, 0
	v_dot4_i32_i8 v58, v73, s48, 0
	v_dot4_i32_i8 v59, v73, s56, 0
	v_dot4_i32_i8 v56, v65, s49, v56
	v_dot4_i32_i8 v57, v65, s57, v57
	v_dot4_i32_i8 v58, v74, s49, v58
	v_dot4_i32_i8 v59, v74, s57, v59
	v_dot4_i32_i8 v56, v66, s50, v56
	v_dot4_i32_i8 v57, v66, s58, v57
	v_dot4_i32_i8 v58, v75, s50, v58
	v_dot4_i32_i8 v59, v75, s58, v59
	v_dot4_i32_i8 v56, v67, s51, v56
	v_dot4_i32_i8 v57, v67, s59, v57
	v_dot4_i32_i8 v58, v76, s51, v58
	v_dot4_i32_i8 v59, v76, s59, v59
	v_dot4_i32_i8 v56, v68, s52, v56
	v_dot4_i32_i8 v57, v68, s60, v57
	v_dot4_i32_i8 v58, v77, s52, v58
	v_dot4_i32_i8 v59, v77, s60, v59
	v_dot4_i32_i8 v56, v69, s53, v56
	v_dot4_i32_i8 v57, v69, s61, v57
	v_dot4_i32_i8 v58, v78, s53, v58
	v_dot4_i32_i8 v59, v78, s61, v59
	v_dot4_i32_i8 v56, v70, s54, v56
	v_dot4_i32_i8 v57, v70, s62, v57
	v_dot4_i32_i8 v58, v79, s54, v58
	v_dot4_i32_i8 v59, v79, s62, v59
	v_dot4_i32_i8 v56, v71, s55, v56
	v_dot4_i32_i8 v57, v71, s63, v57
	v_dot4_i32_i8 v58, v80, s55, v58
	v_dot4_i32_i8 v59, v80, s63, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v36, v60, v56
	v_fmac_f32_e32 v37, v61, v57
	v_fmac_f32_e32 v52, v62, v58
	v_fmac_f32_e32 v53, v63, v59
	v_mul_f32_e32 v60, s82, v3
	v_mul_f32_e32 v61, s83, v3
	v_mul_f32_e32 v62, s82, v4
	v_mul_f32_e32 v63, s83, v4
	v_dot4_i32_i8 v56, v64, s64, 0
	v_dot4_i32_i8 v57, v64, s72, 0
	v_dot4_i32_i8 v58, v73, s64, 0
	v_dot4_i32_i8 v59, v73, s72, 0
	v_dot4_i32_i8 v56, v65, s65, v56
	v_dot4_i32_i8 v57, v65, s73, v57
	v_dot4_i32_i8 v58, v74, s65, v58
	v_dot4_i32_i8 v59, v74, s73, v59
	v_dot4_i32_i8 v56, v66, s66, v56
	v_dot4_i32_i8 v57, v66, s74, v57
	v_dot4_i32_i8 v58, v75, s66, v58
	v_dot4_i32_i8 v59, v75, s74, v59
	v_dot4_i32_i8 v56, v67, s67, v56
	v_dot4_i32_i8 v57, v67, s75, v57
	v_dot4_i32_i8 v58, v76, s67, v58
	v_dot4_i32_i8 v59, v76, s75, v59
	v_dot4_i32_i8 v56, v68, s68, v56
	v_dot4_i32_i8 v57, v68, s76, v57
	v_dot4_i32_i8 v58, v77, s68, v58
	v_dot4_i32_i8 v59, v77, s76, v59
	v_dot4_i32_i8 v56, v69, s69, v56
	v_dot4_i32_i8 v57, v69, s77, v57
	v_dot4_i32_i8 v58, v78, s69, v58
	v_dot4_i32_i8 v59, v78, s77, v59
	v_dot4_i32_i8 v56, v70, s70, v56
	v_dot4_i32_i8 v57, v70, s78, v57
	v_dot4_i32_i8 v58, v79, s70, v58
	v_dot4_i32_i8 v59, v79, s78, v59
	v_dot4_i32_i8 v56, v71, s71, v56
	v_dot4_i32_i8 v57, v71, s79, v57
	v_dot4_i32_i8 v58, v80, s71, v58
	v_dot4_i32_i8 v59, v80, s79, v59
	v_cvt_f32_i32_e32 v56, v56
	v_cvt_f32_i32_e32 v57, v57
	v_cvt_f32_i32_e32 v58, v58
	v_cvt_f32_i32_e32 v59, v59
	v_fmac_f32_e32 v38, v60, v56
	v_fmac_f32_e32 v39, v61, v57
	v_fmac_f32_e32 v54, v62, v58
	v_fmac_f32_e32 v55, v63, v59
	s_cmp_lg_u32 s98, 0
	s_cbranch_scc1 .Lq8_kloop
.Lq8_done:
	s_mul_i32 s0, s92, s86
	s_mul_hi_u32 s1, s92, s86
	s_add_u32 s0, s0, s93
	s_addc_u32 s1, s1, 0
	s_lshl_b64 s[0:1], s[0:1], 2
	s_add_u32 s84, s84, s0
	s_addc_u32 s85, s85, s1
	s_lshl_b32 s86, s86, 2
	v_lshlrev_b32_e32 v2, 2, v0
	s_cmp_lg_u32 s87, 0
	s_cbranch_scc1 .Lq8_store_add
	global_store_dword v2, v24, s[84:85]
	global_store_dword v2, v40, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v25, s[84:85]
	global_store_dword v2, v41, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v26, s[84:85]
	global_store_dword v2, v42, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v27, s[84:85]
	global_store_dword v2, v43, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v28, s[84:85]
	global_store_dword v2, v44, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v29, s[84:85]
	global_store_dword v2, v45, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v30, s[84:85]
	global_store_dword v2, v46, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v31, s[84:85]
	global_store_dword v2, v47, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v32, s[84:85]
	global_store_dword v2, v48, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v33, s[84:85]
	global_store_dword v2, v49, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v34, s[84:85]
	global_store_dword v2, v50, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v35, s[84:85]
	global_store_dword v2, v51, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v36, s[84:85]
	global_store_dword v2, v52, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v37, s[84:85]
	global_store_dword v2, v53, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v38, s[84:85]
	global_store_dword v2, v54, s[84:85] offset:256
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	global_store_dword v2, v39, s[84:85]
	global_store_dword v2, v55, s[84:85] offset:256
	s_endpgm
.Lq8_store_add:
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip0
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v24, v3, v24
	v_add_f32_e32 v40, v4, v40
	global_store_dword v2, v24, s[84:85]
	global_store_dword v2, v40, s[84:85] offset:256
.Lq8_add_skip0:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip1
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v25, v3, v25
	v_add_f32_e32 v41, v4, v41
	global_store_dword v2, v25, s[84:85]
	global_store_dword v2, v41, s[84:85] offset:256
.Lq8_add_skip1:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip2
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v26, v3, v26
	v_add_f32_e32 v42, v4, v42
	global_store_dword v2, v26, s[84:85]
	global_store_dword v2, v42, s[84:85] offset:256
.Lq8_add_skip2:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip3
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v27, v3, v27
	v_add_f32_e32 v43, v4, v43
	global_store_dword v2, v27, s[84:85]
	global_store_dword v2, v43, s[84:85] offset:256
.Lq8_add_skip3:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip4
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v28, v3, v28
	v_add_f32_e32 v44, v4, v44
	global_store_dword v2, v28, s[84:85]
	global_store_dword v2, v44, s[84:85] offset:256
.Lq8_add_skip4:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip5
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v29, v3, v29
	v_add_f32_e32 v45, v4, v45
	global_store_dword v2, v29, s[84:85]
	global_store_dword v2, v45, s[84:85] offset:256
.Lq8_add_skip5:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip6
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v30, v3, v30
	v_add_f32_e32 v46, v4, v46
	global_store_dword v2, v30, s[84:85]
	global_store_dword v2, v46, s[84:85] offset:256
.Lq8_add_skip6:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip7
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v31, v3, v31
	v_add_f32_e32 v47, v4, v47
	global_store_dword v2, v31, s[84:85]
	global_store_dword v2, v47, s[84:85] offset:256
.Lq8_add_skip7:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip8
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v32, v3, v32
	v_add_f32_e32 v48, v4, v48
	global_store_dword v2, v32, s[84:85]
	global_store_dword v2, v48, s[84:85] offset:256
.Lq8_add_skip8:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip9
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v33, v3, v33
	v_add_f32_e32 v49, v4, v49
	global_store_dword v2, v33, s[84:85]
	global_store_dword v2, v49, s[84:85] offset:256
.Lq8_add_skip9:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip10
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v34, v3, v34
	v_add_f32_e32 v50, v4, v50
	global_store_dword v2, v34, s[84:85]
	global_store_dword v2, v50, s[84:85] offset:256
.Lq8_add_skip10:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip11
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v35, v3, v35
	v_add_f32_e32 v51, v4, v51
	global_store_dword v2, v35, s[84:85]
	global_store_dword v2, v51, s[84:85] offset:256
.Lq8_add_skip11:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip12
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v36, v3, v36
	v_add_f32_e32 v52, v4, v52
	global_store_dword v2, v36, s[84:85]
	global_store_dword v2, v52, s[84:85] offset:256
.Lq8_add_skip12:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip13
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v37, v3, v37
	v_add_f32_e32 v53, v4, v53
	global_store_dword v2, v37, s[84:85]
	global_store_dword v2, v53, s[84:85] offset:256
.Lq8_add_skip13:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip14
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v38, v3, v38
	v_add_f32_e32 v54, v4, v54
	global_store_dword v2, v38, s[84:85]
	global_store_dword v2, v54, s[84:85] offset:256
.Lq8_add_skip14:
	s_add_u32 s92, s92, 1
	s_add_u32 s84, s84, s86
	s_addc_u32 s85, s85, 0
	s_cmp_lt_u32 s92, s99
	s_cbranch_scc1 .Lq8_add_skip15
	global_load_dword v3, v2, s[84:85]
	global_load_dword v4, v2, s[84:85] offset:256
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v39, v3, v39
	v_add_f32_e32 v55, v4, v55
	global_store_dword v2, v39, s[84:85]
	global_store_dword v2, v55, s[84:85] offset:256
.Lq8_add_skip15:
	s_endpgm
.Lq8_func_end:
	.section	.rodata,#alloc
	.p2align	6
	.amdhsa_kernel llmx_q8_0_tile8_gfx906
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 60
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 82
		.amdhsa_next_free_sgpr 100
		.amdhsa_reserve_vcc 0
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
	.end_amdhsa_kernel
	.text
	.size	llmx_q8_0_tile8_gfx906, .Lq8_func_end-llmx_q8_0_tile8_gfx906
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
      - .offset:         60
        .size:           4
        .value_kind:     by_value
      - .offset:         64
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 68
    .max_flat_workgroup_size: 1024
    .name:           llmx_q4_k_tile8_gfx906
    .private_segment_fixed_size: 0
    .sgpr_count:     103
    .sgpr_spill_count: 0
    .symbol:         llmx_q4_k_tile8_gfx906.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     74
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         32
        .size:           8
        .value_kind:     global_buffer
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
      - .offset:         60
        .size:           4
        .value_kind:     by_value
      - .offset:         64
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 68
    .max_flat_workgroup_size: 1024
    .name:           llmx_q4_kt_tile8_gfx906
    .private_segment_fixed_size: 0
    .sgpr_count:     103
    .sgpr_spill_count: 0
    .symbol:         llmx_q4_kt_tile8_gfx906.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     75
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .offset:         32
        .size:           4
        .value_kind:     by_value
      - .offset:         36
        .size:           4
        .value_kind:     by_value
      - .offset:         40
        .size:           4
        .value_kind:     by_value
      - .offset:         44
        .size:           4
        .value_kind:     by_value
      - .offset:         48
        .size:           4
        .value_kind:     by_value
      - .offset:         52
        .size:           4
        .value_kind:     by_value
      - .offset:         56
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 60
    .max_flat_workgroup_size: 1024
    .name:           llmx_q8_0_tile8_gfx906
    .private_segment_fixed_size: 0
    .sgpr_count:     100
    .sgpr_spill_count: 0
    .symbol:         llmx_q8_0_tile8_gfx906.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     82
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx906:xnack-
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
