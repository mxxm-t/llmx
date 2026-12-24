// llmx_attention_tile256_gfx906: the 256-wide prompt tile over an f16 cache, written in gfx906 assembly for two waves a SIMD.
// Its C++ twin and reference is llmx_attention_tile256_h (gpu/kernels/f32.gpu): the same arguments and bits, the operations of a row in the same order.
// It needs 256 threads a group, blocks of a multiple of 8 tokens, 1 <= heads_kv <= n_head and K and V of halves, which the launch holds (gpu/backend_core.hpp).
// Built for xnack- alone: the fetches load over their address registers, so a replayed load would read a wrong address.
// O holds the totals between folds, as the twin's.
// VGPR: q 0-31, acc 32-63, partial scores and weights 64-71, two read banks 72-103 (temporaries outside the phases), keys 104-107 and values 108-111 ahead.
// VGPR: read base 112, key and value write addresses 113-114, thread offset 115, lane partners 116-118, window maximum and sum 119-120.
// VGPR: total maximum and two-float denominator 121-123, lane minus tile row 124, weight slots 125-126.
// SGPR: kernargs 8-24, the view 26-31, tile, head and KV head 32-34, tile end, token and block offset 35-37, block pointer 38-39, K and V bases 40-43.
// SGPR: entry exec 44-45, live rows 46-47, lane masks 48-53, constants 54-58, remaining rows to view pointer 59-65, last row 66, scratch 0-3, 7 and 68-69.
// LDS: two buffers 8 KiB apart, each 4 KiB of keys then 4 KiB of values, and 1 KiB of weights at 16 KiB.
// The online softmax of the row over its eight lanes, once for a tile whose tokens every row sees and once at .Lheld_22, so the plain tile takes one branch.
.macro row_softmax
	v_max_f32 v88, s54, v64
	ds_bpermute_b32 v89, v116, v88
	s_waitcnt lgkmcnt(0)
	v_max_f32 v88, v88, v89
	ds_bpermute_b32 v89, v117, v88
	s_waitcnt lgkmcnt(0)
	v_max_f32 v88, v88, v89
	ds_bpermute_b32 v89, v118, v88
	s_waitcnt lgkmcnt(0)
	v_max_f32 v88, v88, v89
	v_max_f32 v90, v119, v88
	v_sub_f32 v91, v64, v90
	v_sub_f32 v92, v119, v90
	v_mul_f32 v94, s56, v91
	v_fma_f32 v95, v91, s56, -v94
	v_rndne_f32 v96, v94
	v_fmac_f32 v95, 0x32a5705f, v91
	v_sub_f32 v94, v94, v96
	v_add_f32 v94, v94, v95
	v_exp_f32 v93, v94
	v_cvt_i32_f32 v96, v96
	v_ldexp_f32 v93, v93, v96
	v_cmp_ngt_f32 vcc, s57, v91
	v_cndmask_b32 v93, 0, v93, vcc
	v_cmp_nlt_f32 vcc, s58, v91
	v_mov_b32 v96, s55
	v_cndmask_b32 v93, v96, v93, vcc
	v_cmp_neq_f32 vcc, s54, v64
	v_cndmask_b32 v93, 0, v93, vcc
	ds_write_b32 v125, v93 offset:16384
	ds_bpermute_b32 v94, v116, v93
	v_mul_f32 v98, s56, v92
	v_fma_f32 v99, v92, s56, -v98
	v_rndne_f32 v100, v98
	v_fmac_f32 v99, 0x32a5705f, v92
	v_sub_f32 v98, v98, v100
	v_add_f32 v98, v98, v99
	v_exp_f32 v97, v98
	v_cvt_i32_f32 v100, v100
	v_ldexp_f32 v97, v97, v100
	v_cmp_ngt_f32 vcc, s57, v92
	v_cndmask_b32 v97, 0, v97, vcc
	v_cmp_nlt_f32 vcc, s58, v92
	v_mov_b32 v100, s55
	v_cndmask_b32 v97, v100, v97, vcc
	v_cmp_eq_f32 vcc, s54, v90
	v_cndmask_b32_e64 v97, v97, 1.0, vcc
	s_waitcnt lgkmcnt(0)
	v_add_f32 v93, v93, v94
	ds_bpermute_b32 v94, v117, v93
	s_waitcnt lgkmcnt(0)
	v_add_f32 v93, v93, v94
	ds_bpermute_b32 v94, v118, v93
	s_waitcnt lgkmcnt(0)
	v_add_f32 v93, v93, v94
	ds_read_b128 v[64:67], v126 offset:16384
	ds_read_b128 v[68:71], v126 offset:16400
	v_fma_f32 v120, v120, v97, v93
	v_mov_b32 v119, v90
	v_cmp_neq_f32 vcc, 1.0, v97
	s_cbranch_vccz .Lnocorr\@
	v_mul_f32 v32, v32, v97
	v_mul_f32 v33, v33, v97
	v_mul_f32 v34, v34, v97
	v_mul_f32 v35, v35, v97
	v_mul_f32 v36, v36, v97
	v_mul_f32 v37, v37, v97
	v_mul_f32 v38, v38, v97
	v_mul_f32 v39, v39, v97
	v_mul_f32 v40, v40, v97
	v_mul_f32 v41, v41, v97
	v_mul_f32 v42, v42, v97
	v_mul_f32 v43, v43, v97
	v_mul_f32 v44, v44, v97
	v_mul_f32 v45, v45, v97
	v_mul_f32 v46, v46, v97
	v_mul_f32 v47, v47, v97
	v_mul_f32 v48, v48, v97
	v_mul_f32 v49, v49, v97
	v_mul_f32 v50, v50, v97
	v_mul_f32 v51, v51, v97
	v_mul_f32 v52, v52, v97
	v_mul_f32 v53, v53, v97
	v_mul_f32 v54, v54, v97
	v_mul_f32 v55, v55, v97
	v_mul_f32 v56, v56, v97
	v_mul_f32 v57, v57, v97
	v_mul_f32 v58, v58, v97
	v_mul_f32 v59, v59, v97
	v_mul_f32 v60, v60, v97
	v_mul_f32 v61, v61, v97
	v_mul_f32 v62, v62, v97
	v_mul_f32 v63, v63, v97
.Lnocorr\@:
.endm
	.amdgcn_target "amdgcn-amd-amdhsa--gfx906:xnack-"
	.amdhsa_code_object_version 6
	.text
	.protected	llmx_attention_tile256_gfx906
	.globl	llmx_attention_tile256_gfx906
	.p2align	8
	.type	llmx_attention_tile256_gfx906,@function
llmx_attention_tile256_gfx906:
// The view, tile and heads of this group, the thread constants, the scaled query and the zeroed output row.
	s_load_dwordx8 s[8:15], s[4:5], 0x20
	s_load_dwordx8 s[16:23], s[4:5], 0x0
	s_load_dword s24, s[4:5], 0x48
	s_mov_b64 s[44:45], exec
	s_waitcnt lgkmcnt(0)
	s_mov_b64 s[0:1], s[10:11]
	s_mov_b64 s[64:65], s[10:11]
	s_mov_b32 s2, 1
.Lview_1:
	s_cmp_ge_i32 s2, s12
	s_cbranch_scc1 .Lviewd_3
	s_add_u32 s64, s64, 20
	s_addc_u32 s65, s65, 0
	s_load_dword s3, s[64:65], 0x10
	s_waitcnt lgkmcnt(0)
	s_mul_i32 s3, s3, s13
	s_cmp_ge_i32 s6, s3
	s_cbranch_scc0 .Lviewn_2
	s_mov_b64 s[0:1], s[64:65]
.Lviewn_2:
	s_add_i32 s2, s2, 1
	s_branch .Lview_1
.Lviewd_3:
	s_load_dwordx4 s[28:31], s[0:1], 0x0
	s_load_dword s26, s[0:1], 0x10
	s_waitcnt lgkmcnt(0)
	s_mul_i32 s3, s26, s13
	s_sub_i32 s27, s6, s3
	s_mov_b32 s2, 0
	s_mov_b32 s33, s27
.Ldh_4:
	s_cmp_lt_u32 s33, s13
	s_cbranch_scc1 .Ldh_5
	s_sub_u32 s33, s33, s13
	s_add_u32 s2, s2, 1
	s_branch .Ldh_4
.Ldh_5:
	s_add_i32 s3, s29, 31
	s_lshr_b32 s3, s3, 5
	s_sub_i32 s3, s3, 1
	s_sub_i32 s32, s3, s2
	s_mov_b32 s3, 0
	s_mov_b32 s2, s13
.Ldg_6:
	s_cmp_lt_u32 s2, s14
	s_cbranch_scc1 .Ldg_7
	s_sub_u32 s2, s2, s14
	s_add_u32 s3, s3, 1
	s_branch .Ldg_6
.Ldg_7:
	s_mov_b32 s7, s3
	s_mov_b32 s34, 0
	s_mov_b32 s2, s33
.Ldk_8:
	s_cmp_lt_u32 s2, s7
	s_cbranch_scc1 .Ldk_9
	s_sub_u32 s2, s2, s7
	s_add_u32 s34, s34, 1
	s_branch .Ldk_8
.Ldk_9:
	s_lshl_b32 s60, s32, 5
	s_add_i32 s3, s60, 32
	s_min_i32 s3, s3, s29
	s_add_i32 s35, s3, s30
	s_add_i32 s3, s30, s60
	s_add_i32 s63, s3, 1
	s_sub_i32 s66, s29, 1
	s_mov_b32 s2, s31
	s_ashr_i32 s3, s31, 31
	s_lshl_b64 s[2:3], s[2:3], 2
	s_add_u32 s38, s8, s2
	s_addc_u32 s39, s9, s3
	s_mov_b32 s48, 0xf0f0f0f0
	s_mov_b32 s49, 0xf0f0f0f0
	s_mov_b32 s50, 0xcccccccc
	s_mov_b32 s51, 0xcccccccc
	s_mov_b32 s52, 0xaaaaaaaa
	s_mov_b32 s53, 0xaaaaaaaa
	s_mov_b32 s54, 0xff800000
	s_mov_b32 s55, 0x7f800000
	s_mov_b32 s56, 0x3fb8aa3b
	s_mov_b32 s57, 0xc2ce8ed0
	s_mov_b32 s58, 0x42b17218
	v_lshlrev_b32 v115, 4, v0
	v_and_b32 v88, 63, v0
	v_xor_b32 v116, 1, v88
	v_lshlrev_b32 v116, 2, v116
	v_xor_b32 v117, 2, v88
	v_lshlrev_b32 v117, 2, v117
	v_xor_b32 v118, 4, v88
	v_lshlrev_b32 v118, 2, v118
	v_and_b32 v88, 7, v0
	v_lshlrev_b32 v112, 4, v88
	v_lshrrev_b32 v89, 3, v0
	v_sub_u32 v124, v88, v89
	v_lshlrev_b32 v125, 2, v0
	v_and_b32 v126, -8, v0
	v_lshlrev_b32 v126, 2, v126
	v_and_b32 v113, 0xf8, v0
	v_lshlrev_b32 v113, 4, v113
	v_and_b32 v88, 3, v0
	v_lshlrev_b32 v88, 5, v88
	v_or_b32 v113, v113, v88
	v_and_b32 v88, 4, v0
	v_lshlrev_b32 v88, 1, v88
	v_or_b32 v113, v113, v88
	v_or_b32 v114, 0x1000, v113
	v_add_u32 v89, s60, v89
	v_cmp_gt_i32_e64 s[46:47], s29, v89
	v_lshrrev_b32 v92, 7, v115
	v_add_u32 v92, s60, v92
	v_min_i32 v92, s66, v92
	v_add_u32 v92, s28, v92
	v_mul_lo_u32 v92, v92, s13
	v_add_u32 v92, s33, v92
	v_lshrrev_b32 v91, 22, v92
	v_lshlrev_b32 v90, 10, v92
	v_and_b32 v92, 0x70, v115
	v_or_b32 v90, v90, v92
	v_add_co_u32 v90, vcc, s16, v90
	v_mov_b32 v92, s17
	v_addc_co_u32 v91, vcc, v92, v91, vcc
	global_load_dwordx4 v[0:3], v[90:91], off offset:0
	global_load_dwordx4 v[4:7], v[90:91], off offset:128
	global_load_dwordx4 v[8:11], v[90:91], off offset:256
	global_load_dwordx4 v[12:15], v[90:91], off offset:384
	global_load_dwordx4 v[16:19], v[90:91], off offset:512
	global_load_dwordx4 v[20:23], v[90:91], off offset:640
	global_load_dwordx4 v[24:27], v[90:91], off offset:768
	global_load_dwordx4 v[28:31], v[90:91], off offset:896
	v_lshrrev_b32 v92, 7, v115
	v_add_u32 v92, s60, v92
	v_min_i32 v92, s66, v92
	v_add_u32 v92, s28, v92
	v_mul_lo_u32 v92, v92, s13
	v_add_u32 v92, s33, v92
	v_lshrrev_b32 v94, 22, v92
	v_lshlrev_b32 v93, 10, v92
	v_and_b32 v92, 0x70, v115
	v_or_b32 v93, v93, v92
	v_add_co_u32 v93, vcc, s18, v93
	v_mov_b32 v92, s19
	v_addc_co_u32 v94, vcc, v92, v94, vcc
	v_mov_b32 v96, 0
	v_mov_b32 v97, 0
	v_mov_b32 v98, 0
	v_mov_b32 v99, 0
	s_mov_b64 exec, s[46:47]
	global_store_dwordx4 v[93:94], v[96:99], off offset:0
	global_store_dwordx4 v[93:94], v[96:99], off offset:128
	global_store_dwordx4 v[93:94], v[96:99], off offset:256
	global_store_dwordx4 v[93:94], v[96:99], off offset:384
	global_store_dwordx4 v[93:94], v[96:99], off offset:512
	global_store_dwordx4 v[93:94], v[96:99], off offset:640
	global_store_dwordx4 v[93:94], v[96:99], off offset:768
	global_store_dwordx4 v[93:94], v[96:99], off offset:896
	s_mov_b64 exec, s[44:45]
	v_mov_b32 v119, s54
	v_mov_b32 v121, s54
	v_mov_b32 v120, 0
	v_mov_b32 v122, 0
	v_mov_b32 v123, 0
	v_mov_b32 v32, 0
	v_mov_b32 v33, 0
	v_mov_b32 v34, 0
	v_mov_b32 v35, 0
	v_mov_b32 v36, 0
	v_mov_b32 v37, 0
	v_mov_b32 v38, 0
	v_mov_b32 v39, 0
	v_mov_b32 v40, 0
	v_mov_b32 v41, 0
	v_mov_b32 v42, 0
	v_mov_b32 v43, 0
	v_mov_b32 v44, 0
	v_mov_b32 v45, 0
	v_mov_b32 v46, 0
	v_mov_b32 v47, 0
	v_mov_b32 v48, 0
	v_mov_b32 v49, 0
	v_mov_b32 v50, 0
	v_mov_b32 v51, 0
	v_mov_b32 v52, 0
	v_mov_b32 v53, 0
	v_mov_b32 v54, 0
	v_mov_b32 v55, 0
	v_mov_b32 v56, 0
	v_mov_b32 v57, 0
	v_mov_b32 v58, 0
	v_mov_b32 v59, 0
	v_mov_b32 v60, 0
	v_mov_b32 v61, 0
	v_mov_b32 v62, 0
	v_mov_b32 v63, 0
	s_waitcnt vmcnt(0)
	v_mul_f32 v0, s24, v0
	v_mul_f32 v1, s24, v1
	v_mul_f32 v2, s24, v2
	v_mul_f32 v3, s24, v3
	v_mul_f32 v4, s24, v4
	v_mul_f32 v5, s24, v5
	v_mul_f32 v6, s24, v6
	v_mul_f32 v7, s24, v7
	v_mul_f32 v8, s24, v8
	v_mul_f32 v9, s24, v9
	v_mul_f32 v10, s24, v10
	v_mul_f32 v11, s24, v11
	v_mul_f32 v12, s24, v12
	v_mul_f32 v13, s24, v13
	v_mul_f32 v14, s24, v14
	v_mul_f32 v15, s24, v15
	v_mul_f32 v16, s24, v16
	v_mul_f32 v17, s24, v17
	v_mul_f32 v18, s24, v18
	v_mul_f32 v19, s24, v19
	v_mul_f32 v20, s24, v20
	v_mul_f32 v21, s24, v21
	v_mul_f32 v22, s24, v22
	v_mul_f32 v23, s24, v23
	v_mul_f32 v24, s24, v24
	v_mul_f32 v25, s24, v25
	v_mul_f32 v26, s24, v26
	v_mul_f32 v27, s24, v27
	v_mul_f32 v28, s24, v28
	v_mul_f32 v29, s24, v29
	v_mul_f32 v30, s24, v30
	v_mul_f32 v31, s24, v31
	s_mov_b32 s36, 0
	s_mov_b32 s37, 0
	s_mov_b32 s62, 32
// Eight halves of K and of V for this thread, zero past the last token: those lanes are zeroed before the loads are issued, so no register is written under its load.
	s_cmp_eq_u32 s37, 0
	s_cbranch_scc0 .Lfblk_10
	s_load_dword s2, s[38:39], 0x0
	s_add_u32 s38, s38, 4
	s_addc_u32 s39, s39, 0
	s_waitcnt lgkmcnt(0)
	s_mul_hi_u32 s1, s2, s14
	s_mul_i32 s0, s2, s14
	s_add_u32 s0, s0, s34
	s_addc_u32 s1, s1, 0
	s_mul_i32 s3, s1, s15
	s_mul_hi_u32 s2, s0, s15
	s_mul_i32 s0, s0, s15
	s_add_u32 s1, s2, s3
	s_lshl_b64 s[0:1], s[0:1], 9
	s_add_u32 s40, s20, s0
	s_addc_u32 s41, s21, s1
	s_add_u32 s42, s22, s0
	s_addc_u32 s43, s23, s1
.Lfblk_10:
	v_add_co_u32 v104, vcc, s40, v115
	v_mov_b32 v105, s41
	v_addc_co_u32 v105, vcc, 0, v105, vcc
	v_add_co_u32 v108, vcc, s42, v115
	v_mov_b32 v109, s43
	v_addc_co_u32 v109, vcc, 0, v109, vcc
	s_sub_i32 s2, s35, s36
	s_cmp_ge_i32 s2, 8
	s_cbranch_scc0 .Lfpart_11
	global_load_dwordx4 v[104:107], v[104:105], off
	global_load_dwordx4 v[108:111], v[108:109], off
	s_branch .Lfdone_12
.Lfpart_11:
	v_lshrrev_b32 v106, 9, v115
	v_cmp_gt_i32 vcc, s2, v106
	s_andn2_b64 exec, s[44:45], vcc
	v_mov_b32 v104, 0
	v_mov_b32 v105, 0
	v_mov_b32 v106, 0
	v_mov_b32 v107, 0
	v_mov_b32 v108, 0
	v_mov_b32 v109, 0
	v_mov_b32 v110, 0
	v_mov_b32 v111, 0
	s_and_b64 exec, s[44:45], vcc
	global_load_dwordx4 v[104:107], v[104:105], off
	global_load_dwordx4 v[108:111], v[108:109], off
	s_mov_b64 exec, s[44:45]
.Lfdone_12:
	s_add_u32 s40, s40, 0x1000
	s_addc_u32 s41, s41, 0
	s_add_u32 s42, s42, 0x1000
	s_addc_u32 s43, s43, 0
	s_add_i32 s37, s37, 8
	s_cmp_ge_i32 s37, s15
	s_cselect_b32 s37, 0, s37
// The fetched halves into the staging buffer, then the other buffer is addressed.
	s_waitcnt vmcnt(0)
	ds_write2_b64 v113, v[104:105], v[106:107] offset1:2
	ds_write2_b64 v114, v[108:109], v[110:111] offset1:2
	v_xor_b32 v113, 0x2000, v113
	v_xor_b32 v114, 0x2000, v114
	s_waitcnt lgkmcnt(0)
	s_barrier
.Ltile_13:
	s_add_i32 s61, s36, 8
	s_cmp_lt_i32 s61, s35
	s_cbranch_scc0 .Lnofetch_14
// Eight halves of K and of V for this thread, zero past the last token: those lanes are zeroed before the loads are issued, so no register is written under its load.
	s_cmp_eq_u32 s37, 0
	s_cbranch_scc0 .Lfblk_17
	s_load_dword s2, s[38:39], 0x0
	s_add_u32 s38, s38, 4
	s_addc_u32 s39, s39, 0
	s_waitcnt lgkmcnt(0)
	s_mul_hi_u32 s1, s2, s14
	s_mul_i32 s0, s2, s14
	s_add_u32 s0, s0, s34
	s_addc_u32 s1, s1, 0
	s_mul_i32 s3, s1, s15
	s_mul_hi_u32 s2, s0, s15
	s_mul_i32 s0, s0, s15
	s_add_u32 s1, s2, s3
	s_lshl_b64 s[0:1], s[0:1], 9
	s_add_u32 s40, s20, s0
	s_addc_u32 s41, s21, s1
	s_add_u32 s42, s22, s0
	s_addc_u32 s43, s23, s1
.Lfblk_17:
	v_add_co_u32 v104, vcc, s40, v115
	v_mov_b32 v105, s41
	v_addc_co_u32 v105, vcc, 0, v105, vcc
	v_add_co_u32 v108, vcc, s42, v115
	v_mov_b32 v109, s43
	v_addc_co_u32 v109, vcc, 0, v109, vcc
	s_sub_i32 s2, s35, s61
	s_cmp_ge_i32 s2, 8
	s_cbranch_scc0 .Lfpart_18
	global_load_dwordx4 v[104:107], v[104:105], off
	global_load_dwordx4 v[108:111], v[108:109], off
	s_branch .Lfdone_19
.Lfpart_18:
	v_lshrrev_b32 v106, 9, v115
	v_cmp_gt_i32 vcc, s2, v106
	s_andn2_b64 exec, s[44:45], vcc
	v_mov_b32 v104, 0
	v_mov_b32 v105, 0
	v_mov_b32 v106, 0
	v_mov_b32 v107, 0
	v_mov_b32 v108, 0
	v_mov_b32 v109, 0
	v_mov_b32 v110, 0
	v_mov_b32 v111, 0
	s_and_b64 exec, s[44:45], vcc
	global_load_dwordx4 v[104:107], v[104:105], off
	global_load_dwordx4 v[108:111], v[108:109], off
	s_mov_b64 exec, s[44:45]
.Lfdone_19:
	s_add_u32 s40, s40, 0x1000
	s_addc_u32 s41, s41, 0
	s_add_u32 s42, s42, 0x1000
	s_addc_u32 s43, s43, 0
	s_add_i32 s37, s37, 8
	s_cmp_ge_i32 s37, s15
	s_cselect_b32 s37, 0, s37
.Lnofetch_14:
// Partial dots of eight tokens over the 32 dimensions of a lane.
	ds_read_b128 v[72:75], v112 offset:0
	ds_read_b128 v[76:79], v112 offset:128
	ds_read_b128 v[80:83], v112 offset:256
	ds_read_b128 v[84:87], v112 offset:384
	ds_read_b128 v[88:91], v112 offset:512
	ds_read_b128 v[92:95], v112 offset:640
	ds_read_b128 v[96:99], v112 offset:768
	ds_read_b128 v[100:103], v112 offset:896
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v64, v0, v72, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v1, v72, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v2, v73, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v3, v73, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v4, v74, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v5, v74, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v6, v75, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v7, v75, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v64, v8, v76, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v9, v76, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v10, v77, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v11, v77, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v12, v78, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v13, v78, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v14, v79, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v15, v79, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v64, v16, v80, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v17, v80, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v18, v81, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v19, v81, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v20, v82, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v21, v82, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v22, v83, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v23, v83, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v64, v24, v84, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v25, v84, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v26, v85, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v27, v85, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v28, v86, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v29, v86, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v30, v87, v64 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v64, v31, v87, v64 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[72:75], v112 offset:1024
	ds_read_b128 v[76:79], v112 offset:1152
	ds_read_b128 v[80:83], v112 offset:1280
	ds_read_b128 v[84:87], v112 offset:1408
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v65, v0, v88, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v1, v88, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v2, v89, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v3, v89, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v4, v90, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v5, v90, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v6, v91, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v7, v91, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v65, v8, v92, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v9, v92, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v10, v93, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v11, v93, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v12, v94, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v13, v94, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v14, v95, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v15, v95, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v65, v16, v96, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v17, v96, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v18, v97, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v19, v97, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v20, v98, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v21, v98, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v22, v99, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v23, v99, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v65, v24, v100, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v25, v100, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v26, v101, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v27, v101, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v28, v102, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v29, v102, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v30, v103, v65 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v65, v31, v103, v65 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[88:91], v112 offset:1536
	ds_read_b128 v[92:95], v112 offset:1664
	ds_read_b128 v[96:99], v112 offset:1792
	ds_read_b128 v[100:103], v112 offset:1920
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v66, v0, v72, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v1, v72, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v2, v73, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v3, v73, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v4, v74, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v5, v74, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v6, v75, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v7, v75, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v66, v8, v76, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v9, v76, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v10, v77, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v11, v77, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v12, v78, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v13, v78, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v14, v79, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v15, v79, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v66, v16, v80, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v17, v80, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v18, v81, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v19, v81, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v20, v82, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v21, v82, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v22, v83, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v23, v83, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v66, v24, v84, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v25, v84, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v26, v85, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v27, v85, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v28, v86, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v29, v86, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v30, v87, v66 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v66, v31, v87, v66 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[72:75], v112 offset:2048
	ds_read_b128 v[76:79], v112 offset:2176
	ds_read_b128 v[80:83], v112 offset:2304
	ds_read_b128 v[84:87], v112 offset:2432
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v67, v0, v88, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v1, v88, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v2, v89, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v3, v89, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v4, v90, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v5, v90, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v6, v91, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v7, v91, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v67, v8, v92, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v9, v92, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v10, v93, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v11, v93, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v12, v94, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v13, v94, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v14, v95, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v15, v95, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v67, v16, v96, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v17, v96, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v18, v97, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v19, v97, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v20, v98, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v21, v98, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v22, v99, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v23, v99, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v67, v24, v100, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v25, v100, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v26, v101, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v27, v101, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v28, v102, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v29, v102, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v30, v103, v67 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v67, v31, v103, v67 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[88:91], v112 offset:2560
	ds_read_b128 v[92:95], v112 offset:2688
	ds_read_b128 v[96:99], v112 offset:2816
	ds_read_b128 v[100:103], v112 offset:2944
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v68, v0, v72, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v1, v72, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v2, v73, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v3, v73, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v4, v74, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v5, v74, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v6, v75, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v7, v75, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v68, v8, v76, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v9, v76, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v10, v77, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v11, v77, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v12, v78, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v13, v78, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v14, v79, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v15, v79, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v68, v16, v80, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v17, v80, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v18, v81, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v19, v81, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v20, v82, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v21, v82, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v22, v83, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v23, v83, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v68, v24, v84, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v25, v84, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v26, v85, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v27, v85, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v28, v86, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v29, v86, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v30, v87, v68 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v68, v31, v87, v68 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[72:75], v112 offset:3072
	ds_read_b128 v[76:79], v112 offset:3200
	ds_read_b128 v[80:83], v112 offset:3328
	ds_read_b128 v[84:87], v112 offset:3456
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v69, v0, v88, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v1, v88, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v2, v89, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v3, v89, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v4, v90, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v5, v90, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v6, v91, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v7, v91, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v69, v8, v92, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v9, v92, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v10, v93, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v11, v93, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v12, v94, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v13, v94, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v14, v95, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v15, v95, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v69, v16, v96, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v17, v96, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v18, v97, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v19, v97, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v20, v98, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v21, v98, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v22, v99, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v23, v99, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v69, v24, v100, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v25, v100, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v26, v101, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v27, v101, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v28, v102, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v29, v102, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v30, v103, v69 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v69, v31, v103, v69 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[88:91], v112 offset:3584
	ds_read_b128 v[92:95], v112 offset:3712
	ds_read_b128 v[96:99], v112 offset:3840
	ds_read_b128 v[100:103], v112 offset:3968
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v70, v0, v72, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v1, v72, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v2, v73, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v3, v73, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v4, v74, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v5, v74, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v6, v75, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v7, v75, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v70, v8, v76, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v9, v76, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v10, v77, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v11, v77, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v12, v78, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v13, v78, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v14, v79, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v15, v79, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v70, v16, v80, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v17, v80, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v18, v81, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v19, v81, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v20, v82, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v21, v82, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v22, v83, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v23, v83, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v70, v24, v84, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v25, v84, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v26, v85, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v27, v85, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v28, v86, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v29, v86, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v30, v87, v70 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v70, v31, v87, v70 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[72:75], v112 offset:4096
	ds_read_b128 v[76:79], v112 offset:4224
	ds_read_b128 v[80:83], v112 offset:4352
	ds_read_b128 v[84:87], v112 offset:4480
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v71, v0, v88, 0 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v1, v88, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v2, v89, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v3, v89, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v4, v90, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v5, v90, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v6, v91, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v7, v91, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v71, v8, v92, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v9, v92, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v10, v93, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v11, v93, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v12, v94, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v13, v94, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v14, v95, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v15, v95, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v71, v16, v96, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v17, v96, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v18, v97, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v19, v97, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v20, v98, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v21, v98, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v22, v99, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v23, v99, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v71, v24, v100, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v25, v100, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v26, v101, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v27, v101, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v28, v102, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v29, v102, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v30, v103, v71 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v71, v31, v103, v71 op_sel:[0,1,0] op_sel_hi:[0,1,0]
// The butterfly and the online softmax of the row over its eight lanes.
	v_cndmask_b32_e64 v88, v68, v64, s[48:49]
	v_cndmask_b32_e64 v64, v64, v68, s[48:49]
	v_cndmask_b32_e64 v89, v69, v65, s[48:49]
	v_cndmask_b32_e64 v65, v65, v69, s[48:49]
	v_cndmask_b32_e64 v90, v70, v66, s[48:49]
	v_cndmask_b32_e64 v66, v66, v70, s[48:49]
	v_cndmask_b32_e64 v91, v71, v67, s[48:49]
	v_cndmask_b32_e64 v67, v67, v71, s[48:49]
	ds_bpermute_b32 v88, v118, v88
	ds_bpermute_b32 v89, v118, v89
	ds_bpermute_b32 v90, v118, v90
	ds_bpermute_b32 v91, v118, v91
	s_waitcnt lgkmcnt(0)
	v_add_f32 v64, v64, v88
	v_add_f32 v65, v65, v89
	v_add_f32 v66, v66, v90
	v_add_f32 v67, v67, v91
	v_cndmask_b32_e64 v88, v66, v64, s[50:51]
	v_cndmask_b32_e64 v64, v64, v66, s[50:51]
	v_cndmask_b32_e64 v89, v67, v65, s[50:51]
	v_cndmask_b32_e64 v65, v65, v67, s[50:51]
	ds_bpermute_b32 v88, v117, v88
	ds_bpermute_b32 v89, v117, v89
	s_waitcnt lgkmcnt(0)
	v_add_f32 v64, v64, v88
	v_add_f32 v65, v65, v89
	v_cndmask_b32_e64 v88, v65, v64, s[52:53]
	v_cndmask_b32_e64 v64, v64, v65, s[52:53]
	ds_bpermute_b32 v88, v116, v88
	s_waitcnt lgkmcnt(0)
	v_add_f32 v64, v64, v88
	s_sub_i32 s59, s63, s36
	s_cmp_lt_i32 s59, 8
	s_cbranch_scc1 .Lheld_22
	row_softmax
// The weighted sum of the values.
	ds_read_b128 v[88:91], v112 offset:4608
	ds_read_b128 v[92:95], v112 offset:4736
	ds_read_b128 v[96:99], v112 offset:4864
	ds_read_b128 v[100:103], v112 offset:4992
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v32, v64, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v64, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v64, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v64, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v64, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v64, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v64, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v64, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v40, v64, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v64, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v64, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v64, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v64, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v64, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v64, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v64, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v48, v64, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v64, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v64, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v64, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v64, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v64, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v64, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v64, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v56, v64, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v64, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v64, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v64, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v64, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v64, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v64, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v64, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[72:75], v112 offset:5120
	ds_read_b128 v[76:79], v112 offset:5248
	ds_read_b128 v[80:83], v112 offset:5376
	ds_read_b128 v[84:87], v112 offset:5504
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v32, v65, v88, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v65, v88, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v65, v89, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v65, v89, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v65, v90, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v65, v90, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v65, v91, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v65, v91, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v40, v65, v92, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v65, v92, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v65, v93, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v65, v93, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v65, v94, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v65, v94, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v65, v95, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v65, v95, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v48, v65, v96, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v65, v96, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v65, v97, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v65, v97, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v65, v98, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v65, v98, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v65, v99, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v65, v99, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v56, v65, v100, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v65, v100, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v65, v101, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v65, v101, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v65, v102, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v65, v102, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v65, v103, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v65, v103, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[88:91], v112 offset:5632
	ds_read_b128 v[92:95], v112 offset:5760
	ds_read_b128 v[96:99], v112 offset:5888
	ds_read_b128 v[100:103], v112 offset:6016
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v32, v66, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v66, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v66, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v66, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v66, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v66, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v66, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v66, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v40, v66, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v66, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v66, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v66, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v66, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v66, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v66, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v66, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v48, v66, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v66, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v66, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v66, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v66, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v66, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v66, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v66, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v56, v66, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v66, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v66, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v66, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v66, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v66, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v66, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v66, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[72:75], v112 offset:6144
	ds_read_b128 v[76:79], v112 offset:6272
	ds_read_b128 v[80:83], v112 offset:6400
	ds_read_b128 v[84:87], v112 offset:6528
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v32, v67, v88, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v67, v88, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v67, v89, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v67, v89, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v67, v90, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v67, v90, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v67, v91, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v67, v91, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v40, v67, v92, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v67, v92, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v67, v93, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v67, v93, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v67, v94, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v67, v94, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v67, v95, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v67, v95, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v48, v67, v96, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v67, v96, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v67, v97, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v67, v97, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v67, v98, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v67, v98, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v67, v99, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v67, v99, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v56, v67, v100, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v67, v100, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v67, v101, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v67, v101, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v67, v102, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v67, v102, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v67, v103, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v67, v103, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[88:91], v112 offset:6656
	ds_read_b128 v[92:95], v112 offset:6784
	ds_read_b128 v[96:99], v112 offset:6912
	ds_read_b128 v[100:103], v112 offset:7040
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v32, v68, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v68, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v68, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v68, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v68, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v68, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v68, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v68, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v40, v68, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v68, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v68, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v68, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v68, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v68, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v68, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v68, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v48, v68, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v68, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v68, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v68, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v68, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v68, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v68, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v68, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v56, v68, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v68, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v68, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v68, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v68, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v68, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v68, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v68, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[72:75], v112 offset:7168
	ds_read_b128 v[76:79], v112 offset:7296
	ds_read_b128 v[80:83], v112 offset:7424
	ds_read_b128 v[84:87], v112 offset:7552
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v32, v69, v88, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v69, v88, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v69, v89, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v69, v89, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v69, v90, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v69, v90, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v69, v91, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v69, v91, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v40, v69, v92, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v69, v92, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v69, v93, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v69, v93, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v69, v94, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v69, v94, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v69, v95, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v69, v95, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v48, v69, v96, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v69, v96, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v69, v97, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v69, v97, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v69, v98, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v69, v98, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v69, v99, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v69, v99, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v56, v69, v100, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v69, v100, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v69, v101, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v69, v101, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v69, v102, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v69, v102, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v69, v103, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v69, v103, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	ds_read_b128 v[88:91], v112 offset:7680
	ds_read_b128 v[92:95], v112 offset:7808
	ds_read_b128 v[96:99], v112 offset:7936
	ds_read_b128 v[100:103], v112 offset:8064
	s_waitcnt lgkmcnt(7)
	v_fma_mix_f32 v32, v70, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v70, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v70, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v70, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v70, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v70, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v70, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v70, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(6)
	v_fma_mix_f32 v40, v70, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v70, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v70, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v70, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v70, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v70, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v70, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v70, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(5)
	v_fma_mix_f32 v48, v70, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v70, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v70, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v70, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v70, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v70, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v70, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v70, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(4)
	v_fma_mix_f32 v56, v70, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v70, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v70, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v70, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v70, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v70, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v70, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v70, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(3)
	v_fma_mix_f32 v32, v71, v88, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v71, v88, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v71, v89, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v71, v89, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v71, v90, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v71, v90, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v71, v91, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v71, v91, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(2)
	v_fma_mix_f32 v40, v71, v92, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v71, v92, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v71, v93, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v71, v93, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v71, v94, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v71, v94, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v71, v95, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v71, v95, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(1)
	v_fma_mix_f32 v48, v71, v96, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v71, v96, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v71, v97, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v71, v97, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v71, v98, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v71, v98, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v71, v99, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v71, v99, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_waitcnt lgkmcnt(0)
	v_fma_mix_f32 v56, v71, v100, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v71, v100, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v71, v101, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v71, v101, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v71, v102, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v71, v102, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v71, v103, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v71, v103, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
.Lsummed_23:
	s_cmp_lt_i32 s61, s35
	s_cbranch_scc0 .Llast_15
// The fetched halves into the staging buffer, then the other buffer is addressed.
	s_waitcnt vmcnt(0)
	ds_write2_b64 v113, v[104:105], v[106:107] offset1:2
	ds_write2_b64 v114, v[108:109], v[110:111] offset1:2
	v_xor_b32 v113, 0x2000, v113
	v_xor_b32 v114, 0x2000, v114
	v_xor_b32 v112, 0x2000, v112
	s_waitcnt lgkmcnt(0)
	s_barrier
	s_sub_i32 s62, s62, 1
	s_cmp_eq_u32 s62, 0
	s_cbranch_scc1 .Llast_15
.Lnofold_16:
	s_mov_b32 s36, s61
	s_cmp_lt_i32 s36, s35
	s_cbranch_scc1 .Ltile_13
// The division of the totals.
	s_mov_b64 exec, s[46:47]
	v_div_scale_f32 v1, s[68:69], v122, v122, v72
	v_div_scale_f32 v0, vcc, v72, v122, v72
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v72, v3, v122, v72
	v_div_scale_f32 v1, s[68:69], v122, v122, v73
	v_div_scale_f32 v0, vcc, v73, v122, v73
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v73, v3, v122, v73
	v_div_scale_f32 v1, s[68:69], v122, v122, v74
	v_div_scale_f32 v0, vcc, v74, v122, v74
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v74, v3, v122, v74
	v_div_scale_f32 v1, s[68:69], v122, v122, v75
	v_div_scale_f32 v0, vcc, v75, v122, v75
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v75, v3, v122, v75
	global_store_dwordx4 v[67:68], v[72:75], off offset:0
	v_div_scale_f32 v1, s[68:69], v122, v122, v76
	v_div_scale_f32 v0, vcc, v76, v122, v76
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v76, v3, v122, v76
	v_div_scale_f32 v1, s[68:69], v122, v122, v77
	v_div_scale_f32 v0, vcc, v77, v122, v77
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v77, v3, v122, v77
	v_div_scale_f32 v1, s[68:69], v122, v122, v78
	v_div_scale_f32 v0, vcc, v78, v122, v78
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v78, v3, v122, v78
	v_div_scale_f32 v1, s[68:69], v122, v122, v79
	v_div_scale_f32 v0, vcc, v79, v122, v79
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v79, v3, v122, v79
	global_store_dwordx4 v[67:68], v[76:79], off offset:128
	v_div_scale_f32 v1, s[68:69], v122, v122, v80
	v_div_scale_f32 v0, vcc, v80, v122, v80
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v80, v3, v122, v80
	v_div_scale_f32 v1, s[68:69], v122, v122, v81
	v_div_scale_f32 v0, vcc, v81, v122, v81
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v81, v3, v122, v81
	v_div_scale_f32 v1, s[68:69], v122, v122, v82
	v_div_scale_f32 v0, vcc, v82, v122, v82
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v82, v3, v122, v82
	v_div_scale_f32 v1, s[68:69], v122, v122, v83
	v_div_scale_f32 v0, vcc, v83, v122, v83
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v83, v3, v122, v83
	global_store_dwordx4 v[67:68], v[80:83], off offset:256
	v_div_scale_f32 v1, s[68:69], v122, v122, v84
	v_div_scale_f32 v0, vcc, v84, v122, v84
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v84, v3, v122, v84
	v_div_scale_f32 v1, s[68:69], v122, v122, v85
	v_div_scale_f32 v0, vcc, v85, v122, v85
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v85, v3, v122, v85
	v_div_scale_f32 v1, s[68:69], v122, v122, v86
	v_div_scale_f32 v0, vcc, v86, v122, v86
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v86, v3, v122, v86
	v_div_scale_f32 v1, s[68:69], v122, v122, v87
	v_div_scale_f32 v0, vcc, v87, v122, v87
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v87, v3, v122, v87
	global_store_dwordx4 v[67:68], v[84:87], off offset:384
	v_div_scale_f32 v1, s[68:69], v122, v122, v88
	v_div_scale_f32 v0, vcc, v88, v122, v88
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v88, v3, v122, v88
	v_div_scale_f32 v1, s[68:69], v122, v122, v89
	v_div_scale_f32 v0, vcc, v89, v122, v89
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v89, v3, v122, v89
	v_div_scale_f32 v1, s[68:69], v122, v122, v90
	v_div_scale_f32 v0, vcc, v90, v122, v90
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v90, v3, v122, v90
	v_div_scale_f32 v1, s[68:69], v122, v122, v91
	v_div_scale_f32 v0, vcc, v91, v122, v91
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v91, v3, v122, v91
	global_store_dwordx4 v[67:68], v[88:91], off offset:512
	v_div_scale_f32 v1, s[68:69], v122, v122, v92
	v_div_scale_f32 v0, vcc, v92, v122, v92
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v92, v3, v122, v92
	v_div_scale_f32 v1, s[68:69], v122, v122, v93
	v_div_scale_f32 v0, vcc, v93, v122, v93
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v93, v3, v122, v93
	v_div_scale_f32 v1, s[68:69], v122, v122, v94
	v_div_scale_f32 v0, vcc, v94, v122, v94
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v94, v3, v122, v94
	v_div_scale_f32 v1, s[68:69], v122, v122, v95
	v_div_scale_f32 v0, vcc, v95, v122, v95
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v95, v3, v122, v95
	global_store_dwordx4 v[67:68], v[92:95], off offset:640
	v_div_scale_f32 v1, s[68:69], v122, v122, v96
	v_div_scale_f32 v0, vcc, v96, v122, v96
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v96, v3, v122, v96
	v_div_scale_f32 v1, s[68:69], v122, v122, v97
	v_div_scale_f32 v0, vcc, v97, v122, v97
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v97, v3, v122, v97
	v_div_scale_f32 v1, s[68:69], v122, v122, v98
	v_div_scale_f32 v0, vcc, v98, v122, v98
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v98, v3, v122, v98
	v_div_scale_f32 v1, s[68:69], v122, v122, v99
	v_div_scale_f32 v0, vcc, v99, v122, v99
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v99, v3, v122, v99
	global_store_dwordx4 v[67:68], v[96:99], off offset:768
	v_div_scale_f32 v1, s[68:69], v122, v122, v100
	v_div_scale_f32 v0, vcc, v100, v122, v100
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v100, v3, v122, v100
	v_div_scale_f32 v1, s[68:69], v122, v122, v101
	v_div_scale_f32 v0, vcc, v101, v122, v101
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v101, v3, v122, v101
	v_div_scale_f32 v1, s[68:69], v122, v122, v102
	v_div_scale_f32 v0, vcc, v102, v122, v102
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v102, v3, v122, v102
	v_div_scale_f32 v1, s[68:69], v122, v122, v103
	v_div_scale_f32 v0, vcc, v103, v122, v103
	v_rcp_f32 v2, v1
	v_fma_f32 v3, -v1, v2, 1.0
	v_fmac_f32 v2, v3, v2
	v_mul_f32 v4, v0, v2
	v_fma_f32 v3, -v1, v4, v0
	v_fmac_f32 v4, v3, v2
	v_fma_f32 v3, -v1, v4, v0
	v_div_fmas_f32 v3, v3, v2, v4
	v_div_fixup_f32 v103, v3, v122, v103
	global_store_dwordx4 v[67:68], v[100:103], off offset:896
	s_mov_b64 exec, s[44:45]
	s_endpgm
// The same sums where some rows do not see a token: each row adds the tokens it sees, so the inf or NaN of a later one does not reach it, and then the others' zeros where they count.
.Lheld_22:
	v_mov_b32 v88, s54
	v_cmp_gt_i32 vcc, s59, v124
	v_cndmask_b32 v64, v88, v64, vcc
	row_softmax
	v_mbcnt_lo_u32_b32 v88, -1, 0
	v_mbcnt_hi_u32_b32 v88, -1, v88
	v_and_b32 v88, 7, v88
	v_sub_u32 v88, v124, v88
	ds_read_b128 v[72:75], v112 offset:4096
	ds_read_b128 v[76:79], v112 offset:4224
	ds_read_b128 v[80:83], v112 offset:4352
	ds_read_b128 v[84:87], v112 offset:4480
	s_mov_b32 s3, s59
	v_cmp_gt_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_fma_mix_f32 v32, v64, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v64, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v64, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v64, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v64, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v64, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v64, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v64, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, v64, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v64, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v64, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v64, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v64, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v64, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v64, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v64, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, v64, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v64, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v64, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v64, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v64, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v64, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v64, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v64, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, v64, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v64, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v64, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v64, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v64, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v64, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v64, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v64, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
	ds_read_b128 v[72:75], v112 offset:4608
	ds_read_b128 v[76:79], v112 offset:4736
	ds_read_b128 v[80:83], v112 offset:4864
	ds_read_b128 v[84:87], v112 offset:4992
	s_sub_i32 s3, s59, 1
	v_cmp_gt_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_fma_mix_f32 v32, v65, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v65, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v65, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v65, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v65, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v65, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v65, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v65, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, v65, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v65, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v65, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v65, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v65, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v65, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v65, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v65, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, v65, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v65, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v65, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v65, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v65, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v65, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v65, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v65, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, v65, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v65, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v65, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v65, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v65, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v65, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v65, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v65, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
	ds_read_b128 v[72:75], v112 offset:5120
	ds_read_b128 v[76:79], v112 offset:5248
	ds_read_b128 v[80:83], v112 offset:5376
	ds_read_b128 v[84:87], v112 offset:5504
	s_sub_i32 s3, s59, 2
	v_cmp_gt_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_fma_mix_f32 v32, v66, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v66, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v66, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v66, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v66, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v66, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v66, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v66, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, v66, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v66, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v66, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v66, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v66, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v66, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v66, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v66, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, v66, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v66, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v66, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v66, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v66, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v66, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v66, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v66, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, v66, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v66, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v66, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v66, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v66, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v66, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v66, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v66, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
	ds_read_b128 v[72:75], v112 offset:5632
	ds_read_b128 v[76:79], v112 offset:5760
	ds_read_b128 v[80:83], v112 offset:5888
	ds_read_b128 v[84:87], v112 offset:6016
	s_sub_i32 s3, s59, 3
	v_cmp_gt_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_fma_mix_f32 v32, v67, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v67, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v67, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v67, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v67, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v67, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v67, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v67, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, v67, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v67, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v67, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v67, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v67, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v67, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v67, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v67, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, v67, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v67, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v67, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v67, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v67, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v67, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v67, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v67, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, v67, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v67, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v67, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v67, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v67, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v67, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v67, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v67, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
	ds_read_b128 v[72:75], v112 offset:6144
	ds_read_b128 v[76:79], v112 offset:6272
	ds_read_b128 v[80:83], v112 offset:6400
	ds_read_b128 v[84:87], v112 offset:6528
	s_sub_i32 s3, s59, 4
	v_cmp_gt_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_fma_mix_f32 v32, v68, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v68, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v68, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v68, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v68, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v68, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v68, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v68, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, v68, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v68, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v68, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v68, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v68, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v68, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v68, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v68, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, v68, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v68, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v68, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v68, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v68, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v68, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v68, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v68, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, v68, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v68, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v68, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v68, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v68, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v68, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v68, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v68, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
	ds_read_b128 v[72:75], v112 offset:6656
	ds_read_b128 v[76:79], v112 offset:6784
	ds_read_b128 v[80:83], v112 offset:6912
	ds_read_b128 v[84:87], v112 offset:7040
	s_sub_i32 s3, s59, 5
	v_cmp_gt_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_fma_mix_f32 v32, v69, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v69, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v69, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v69, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v69, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v69, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v69, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v69, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, v69, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v69, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v69, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v69, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v69, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v69, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v69, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v69, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, v69, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v69, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v69, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v69, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v69, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v69, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v69, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v69, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, v69, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v69, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v69, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v69, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v69, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v69, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v69, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v69, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
	ds_read_b128 v[72:75], v112 offset:7168
	ds_read_b128 v[76:79], v112 offset:7296
	ds_read_b128 v[80:83], v112 offset:7424
	ds_read_b128 v[84:87], v112 offset:7552
	s_sub_i32 s3, s59, 6
	v_cmp_gt_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_fma_mix_f32 v32, v70, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v70, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v70, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v70, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v70, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v70, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v70, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v70, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, v70, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v70, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v70, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v70, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v70, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v70, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v70, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v70, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, v70, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v70, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v70, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v70, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v70, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v70, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v70, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v70, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, v70, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v70, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v70, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v70, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v70, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v70, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v70, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v70, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
	ds_read_b128 v[72:75], v112 offset:7680
	ds_read_b128 v[76:79], v112 offset:7808
	ds_read_b128 v[80:83], v112 offset:7936
	ds_read_b128 v[84:87], v112 offset:8064
	s_sub_i32 s3, s59, 7
	v_cmp_gt_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_fma_mix_f32 v32, v71, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, v71, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, v71, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, v71, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, v71, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, v71, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, v71, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, v71, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, v71, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, v71, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, v71, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, v71, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, v71, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, v71, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, v71, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, v71, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, v71, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, v71, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, v71, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, v71, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, v71, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, v71, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, v71, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, v71, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, v71, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, v71, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, v71, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, v71, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, v71, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, v71, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, v71, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, v71, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
// A skipped token's zero can change a sum of exactly -0 alone, whose bits are the least integer; without one the sums are the twin's.
	v_min3_i32 v72, v32, v33, v34
	v_min3_i32 v72, v72, v35, v36
	v_min3_i32 v72, v72, v37, v38
	v_min3_i32 v72, v72, v39, v40
	v_min3_i32 v72, v72, v41, v42
	v_min3_i32 v72, v72, v43, v44
	v_min3_i32 v72, v72, v45, v46
	v_min3_i32 v72, v72, v47, v48
	v_min3_i32 v72, v72, v49, v50
	v_min3_i32 v72, v72, v51, v52
	v_min3_i32 v72, v72, v53, v54
	v_min3_i32 v72, v72, v55, v56
	v_min3_i32 v72, v72, v57, v58
	v_min3_i32 v72, v72, v59, v60
	v_min3_i32 v72, v72, v61, v62
	v_min_i32 v72, v72, v63
	v_cmp_eq_u32 vcc, 0x80000000, v72
	s_cbranch_vccz .Lsummed_23
// The products of the tokens a row does not see and its weight of 0, in order: a word keeps its halves' signs, and an inf or NaN counts as -0.
	s_mov_b32 s0, 0x4000400
	s_mov_b32 s1, 0x80008000
	s_mov_b32 s2, 0
	v_mov_b32 v89, v112
.Lzeros_24:
	ds_read_b128 v[72:75], v89 offset:4096
	ds_read_b128 v[76:79], v89 offset:4224
	ds_read_b128 v[80:83], v89 offset:4352
	ds_read_b128 v[84:87], v89 offset:4480
	s_sub_i32 s3, s59, s2
	v_cmp_le_i32 vcc, s3, v88
	s_waitcnt lgkmcnt(0)
	s_and_b64 exec, s[44:45], vcc
	v_pk_add_u16 v72, v72, s0 clamp
	v_and_b32 v72, s1, v72
	v_pk_add_u16 v73, v73, s0 clamp
	v_and_b32 v73, s1, v73
	v_pk_add_u16 v74, v74, s0 clamp
	v_and_b32 v74, s1, v74
	v_pk_add_u16 v75, v75, s0 clamp
	v_and_b32 v75, s1, v75
	v_pk_add_u16 v76, v76, s0 clamp
	v_and_b32 v76, s1, v76
	v_pk_add_u16 v77, v77, s0 clamp
	v_and_b32 v77, s1, v77
	v_pk_add_u16 v78, v78, s0 clamp
	v_and_b32 v78, s1, v78
	v_pk_add_u16 v79, v79, s0 clamp
	v_and_b32 v79, s1, v79
	v_pk_add_u16 v80, v80, s0 clamp
	v_and_b32 v80, s1, v80
	v_pk_add_u16 v81, v81, s0 clamp
	v_and_b32 v81, s1, v81
	v_pk_add_u16 v82, v82, s0 clamp
	v_and_b32 v82, s1, v82
	v_pk_add_u16 v83, v83, s0 clamp
	v_and_b32 v83, s1, v83
	v_pk_add_u16 v84, v84, s0 clamp
	v_and_b32 v84, s1, v84
	v_pk_add_u16 v85, v85, s0 clamp
	v_and_b32 v85, s1, v85
	v_pk_add_u16 v86, v86, s0 clamp
	v_and_b32 v86, s1, v86
	v_pk_add_u16 v87, v87, s0 clamp
	v_and_b32 v87, s1, v87
	v_fma_mix_f32 v32, 0, v72, v32 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v33, 0, v72, v33 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v34, 0, v73, v34 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v35, 0, v73, v35 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v36, 0, v74, v36 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v37, 0, v74, v37 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v38, 0, v75, v38 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v39, 0, v75, v39 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v40, 0, v76, v40 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v41, 0, v76, v41 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v42, 0, v77, v42 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v43, 0, v77, v43 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v44, 0, v78, v44 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v45, 0, v78, v45 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v46, 0, v79, v46 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v47, 0, v79, v47 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v48, 0, v80, v48 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v49, 0, v80, v49 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v50, 0, v81, v50 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v51, 0, v81, v51 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v52, 0, v82, v52 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v53, 0, v82, v53 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v54, 0, v83, v54 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v55, 0, v83, v55 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v56, 0, v84, v56 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v57, 0, v84, v57 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v58, 0, v85, v58 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v59, 0, v85, v59 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v60, 0, v86, v60 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v61, 0, v86, v61 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	v_fma_mix_f32 v62, 0, v87, v62 op_sel_hi:[0,1,0]
	v_fma_mix_f32 v63, 0, v87, v63 op_sel:[0,1,0] op_sel_hi:[0,1,0]
	s_mov_b64 exec, s[44:45]
	v_add_u32 v89, 0x200, v89
	s_add_i32 s2, s2, 1
	s_cmp_lt_i32 s2, 8
	s_cbranch_scc1 .Lzeros_24
	s_branch .Lsummed_23
.Llast_15:
// The fold into the output row, with the denominator as two floats.
	v_max_f32 v64, v121, v119
	v_sub_f32 v72, v121, v64
	v_mul_f32 v73, s56, v72
	v_fma_f32 v74, v72, s56, -v73
	v_rndne_f32 v75, v73
	v_fmac_f32 v74, 0x32a5705f, v72
	v_sub_f32 v73, v73, v75
	v_add_f32 v73, v73, v74
	v_exp_f32 v65, v73
	v_cvt_i32_f32 v75, v75
	v_ldexp_f32 v65, v65, v75
	v_cmp_ngt_f32 vcc, s57, v72
	v_cndmask_b32 v65, 0, v65, vcc
	v_cmp_nlt_f32 vcc, s58, v72
	v_mov_b32 v75, s55
	v_cndmask_b32 v65, v75, v65, vcc
	v_cmp_neq_f32 vcc, s54, v121
	v_cndmask_b32 v65, 0, v65, vcc
	v_sub_f32 v72, v119, v64
	v_mul_f32 v73, s56, v72
	v_fma_f32 v74, v72, s56, -v73
	v_rndne_f32 v75, v73
	v_fmac_f32 v74, 0x32a5705f, v72
	v_sub_f32 v73, v73, v75
	v_add_f32 v73, v73, v74
	v_exp_f32 v66, v73
	v_cvt_i32_f32 v75, v75
	v_ldexp_f32 v66, v66, v75
	v_cmp_ngt_f32 vcc, s57, v72
	v_cndmask_b32 v66, 0, v66, vcc
	v_cmp_nlt_f32 vcc, s58, v72
	v_mov_b32 v75, s55
	v_cndmask_b32 v66, v75, v66, vcc
	v_cmp_neq_f32 vcc, s54, v119
	v_cndmask_b32 v66, 0, v66, vcc
	v_mul_f32 v72, v120, v66
	v_fma_f32 v73, v120, v66, -v72
	v_mul_f32 v74, v122, v65
	v_fma_f32 v75, v122, v65, -v74
	v_add_f32 v76, v72, v74
	v_sub_f32 v77, v76, v72
	v_sub_f32 v78, v76, v77
	v_sub_f32 v78, v72, v78
	v_sub_f32 v79, v74, v77
	v_add_f32 v78, v78, v79
	v_add_f32 v73, v73, v75
	v_add_f32 v73, v73, v78
	v_mul_f32 v75, v123, v65
	v_add_f32 v73, v73, v75
	v_add_f32 v122, v76, v73
	v_sub_f32 v75, v122, v76
	v_sub_f32 v123, v73, v75
	v_lshrrev_b32 v69, 7, v115
	v_add_u32 v69, s60, v69
	v_min_i32 v69, s66, v69
	v_add_u32 v69, s28, v69
	v_mul_lo_u32 v69, v69, s13
	v_add_u32 v69, s33, v69
	v_lshrrev_b32 v68, 22, v69
	v_lshlrev_b32 v67, 10, v69
	v_and_b32 v69, 0x70, v115
	v_or_b32 v67, v67, v69
	v_add_co_u32 v67, vcc, s18, v67
	v_mov_b32 v69, s19
	v_addc_co_u32 v68, vcc, v69, v68, vcc
	s_mov_b64 exec, s[46:47]
	global_load_dwordx4 v[72:75], v[67:68], off offset:0
	global_load_dwordx4 v[76:79], v[67:68], off offset:128
	global_load_dwordx4 v[80:83], v[67:68], off offset:256
	global_load_dwordx4 v[84:87], v[67:68], off offset:384
	global_load_dwordx4 v[88:91], v[67:68], off offset:512
	global_load_dwordx4 v[92:95], v[67:68], off offset:640
	global_load_dwordx4 v[96:99], v[67:68], off offset:768
	global_load_dwordx4 v[100:103], v[67:68], off offset:896
	s_waitcnt vmcnt(0)
	v_mul_f32 v72, v72, v65
	v_fmac_f32 v72, v32, v66
	v_mul_f32 v73, v73, v65
	v_fmac_f32 v73, v33, v66
	v_mul_f32 v74, v74, v65
	v_fmac_f32 v74, v34, v66
	v_mul_f32 v75, v75, v65
	v_fmac_f32 v75, v35, v66
	v_mul_f32 v76, v76, v65
	v_fmac_f32 v76, v36, v66
	v_mul_f32 v77, v77, v65
	v_fmac_f32 v77, v37, v66
	v_mul_f32 v78, v78, v65
	v_fmac_f32 v78, v38, v66
	v_mul_f32 v79, v79, v65
	v_fmac_f32 v79, v39, v66
	v_mul_f32 v80, v80, v65
	v_fmac_f32 v80, v40, v66
	v_mul_f32 v81, v81, v65
	v_fmac_f32 v81, v41, v66
	v_mul_f32 v82, v82, v65
	v_fmac_f32 v82, v42, v66
	v_mul_f32 v83, v83, v65
	v_fmac_f32 v83, v43, v66
	v_mul_f32 v84, v84, v65
	v_fmac_f32 v84, v44, v66
	v_mul_f32 v85, v85, v65
	v_fmac_f32 v85, v45, v66
	v_mul_f32 v86, v86, v65
	v_fmac_f32 v86, v46, v66
	v_mul_f32 v87, v87, v65
	v_fmac_f32 v87, v47, v66
	v_mul_f32 v88, v88, v65
	v_fmac_f32 v88, v48, v66
	v_mul_f32 v89, v89, v65
	v_fmac_f32 v89, v49, v66
	v_mul_f32 v90, v90, v65
	v_fmac_f32 v90, v50, v66
	v_mul_f32 v91, v91, v65
	v_fmac_f32 v91, v51, v66
	v_mul_f32 v92, v92, v65
	v_fmac_f32 v92, v52, v66
	v_mul_f32 v93, v93, v65
	v_fmac_f32 v93, v53, v66
	v_mul_f32 v94, v94, v65
	v_fmac_f32 v94, v54, v66
	v_mul_f32 v95, v95, v65
	v_fmac_f32 v95, v55, v66
	v_mul_f32 v96, v96, v65
	v_fmac_f32 v96, v56, v66
	v_mul_f32 v97, v97, v65
	v_fmac_f32 v97, v57, v66
	v_mul_f32 v98, v98, v65
	v_fmac_f32 v98, v58, v66
	v_mul_f32 v99, v99, v65
	v_fmac_f32 v99, v59, v66
	v_mul_f32 v100, v100, v65
	v_fmac_f32 v100, v60, v66
	v_mul_f32 v101, v101, v65
	v_fmac_f32 v101, v61, v66
	v_mul_f32 v102, v102, v65
	v_fmac_f32 v102, v62, v66
	v_mul_f32 v103, v103, v65
	v_fmac_f32 v103, v63, v66
	global_store_dwordx4 v[67:68], v[72:75], off offset:0
	global_store_dwordx4 v[67:68], v[76:79], off offset:128
	global_store_dwordx4 v[67:68], v[80:83], off offset:256
	global_store_dwordx4 v[67:68], v[84:87], off offset:384
	global_store_dwordx4 v[67:68], v[88:91], off offset:512
	global_store_dwordx4 v[67:68], v[92:95], off offset:640
	global_store_dwordx4 v[67:68], v[96:99], off offset:768
	global_store_dwordx4 v[67:68], v[100:103], off offset:896
	s_mov_b64 exec, s[44:45]
	v_mov_b32 v32, 0
	v_mov_b32 v33, 0
	v_mov_b32 v34, 0
	v_mov_b32 v35, 0
	v_mov_b32 v36, 0
	v_mov_b32 v37, 0
	v_mov_b32 v38, 0
	v_mov_b32 v39, 0
	v_mov_b32 v40, 0
	v_mov_b32 v41, 0
	v_mov_b32 v42, 0
	v_mov_b32 v43, 0
	v_mov_b32 v44, 0
	v_mov_b32 v45, 0
	v_mov_b32 v46, 0
	v_mov_b32 v47, 0
	v_mov_b32 v48, 0
	v_mov_b32 v49, 0
	v_mov_b32 v50, 0
	v_mov_b32 v51, 0
	v_mov_b32 v52, 0
	v_mov_b32 v53, 0
	v_mov_b32 v54, 0
	v_mov_b32 v55, 0
	v_mov_b32 v56, 0
	v_mov_b32 v57, 0
	v_mov_b32 v58, 0
	v_mov_b32 v59, 0
	v_mov_b32 v60, 0
	v_mov_b32 v61, 0
	v_mov_b32 v62, 0
	v_mov_b32 v63, 0
	v_mov_b32 v121, v64
	v_mov_b32 v119, s54
	v_mov_b32 v120, 0
	s_mov_b32 s62, 32
	s_branch .Lnofold_16
.Lfunc_end0:
	.size	llmx_attention_tile256_gfx906, .Lfunc_end0-llmx_attention_tile256_gfx906
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel llmx_attention_tile256_gfx906
		.amdhsa_group_segment_fixed_size 17408
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 76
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
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 127
		.amdhsa_next_free_sgpr 70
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
      - .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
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
      - .offset:         68
        .size:           4
        .value_kind:     by_value
      - .offset:         72
        .size:           4
        .value_kind:     by_value
    .group_segment_fixed_size: 17408
    .kernarg_segment_align: 8
    .kernarg_segment_size: 76
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           llmx_attention_tile256_gfx906
    .private_segment_fixed_size: 0
    .sgpr_count:     72
    .sgpr_spill_count: 0
    .symbol:         llmx_attention_tile256_gfx906.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     127
    .vgpr_spill_count: 0
    .wavefront_size: 64
amdhsa.target:   amdgcn-amd-amdhsa--gfx906:xnack-
amdhsa.version:
  - 1
  - 2
...

	.end_amdgpu_metadata
