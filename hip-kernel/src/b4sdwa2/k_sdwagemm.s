	.amdgcn_target "amdgcn-amd-amdhsa--gfx1010"
	.amdhsa_code_object_version 6
	.text
	.protected	k_sdwagemm
	.globl	k_sdwagemm
	.p2align	8
	.type	k_sdwagemm,@function
k_sdwagemm:
	s_load_dwordx16 s[8:23], s[4:5], 0x0
	s_waitcnt lgkmcnt(0)
	v_mov_b32 v2, s6
	v_mad_u32_u24 v2, v2, 16, v0
	v_mov_b32 v3, s7
	v_mad_u32_u24 v3, v3, 16, v1
	v_mov_b32 v4, s21
	v_mov_b32 v5, s20
	v_mov_b32 v6, 0
	v_mov_b32 v58, 0x80808080
	s_mov_b32 s24, 0
Lloop:
	v_mov_b32 v8, s24
	v_mad_u32_u24 v7, v3, v4, v8
	v_mad_u32_u24 v9, v7, 34, 0
	v_and_b32_e32 v10, 3, v9
	v_and_b32_e32 v11, 0xfffffffc, v9
	global_load_dwordx4 v[12:15], v11, s[8:9] offset:0
	global_load_dwordx4 v[16:19], v11, s[8:9] offset:16
	global_load_dwordx2 v[20:21], v11, s[8:9] offset:32
	v_lshlrev_b32_e32 v42, 2, v7
	global_load_dword v41, v42, s[12:13]
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v22, 3, v10
	v_alignbit_b32 v23, v13, v12, v22
	v_alignbit_b32 v24, v14, v13, v22
	v_alignbit_b32 v25, v15, v14, v22
	v_alignbit_b32 v26, v16, v15, v22
	v_alignbit_b32 v27, v17, v16, v22
	v_alignbit_b32 v28, v18, v17, v22
	v_alignbit_b32 v29, v19, v18, v22
	v_alignbit_b32 v30, v20, v19, v22
	v_alignbit_b32 v31, v21, v20, v22
	v_and_b32_e32 v32, 0xffff, v23
	v_alignbit_b32 v33, v24, v23, 16
	v_alignbit_b32 v34, v25, v24, 16
	v_alignbit_b32 v35, v26, v25, 16
	v_alignbit_b32 v36, v27, v26, 16
	v_alignbit_b32 v37, v28, v27, 16
	v_alignbit_b32 v38, v29, v28, 16
	v_alignbit_b32 v39, v30, v29, 16
	v_alignbit_b32 v40, v31, v30, 16
	v_mad_u32_u24 v43, v8, v5, v2
	v_mad_u32_u24 v44, v43, 36, 0
	v_and_b32_e32 v45, 3, v44
	v_and_b32_e32 v46, 0xfffffffc, v44
	global_load_dwordx4 v[12:15], v46, s[10:11] offset:0
	global_load_dwordx4 v[16:19], v46, s[10:11] offset:16
	global_load_dwordx2 v[20:21], v46, s[10:11] offset:32
	v_lshlrev_b32_e32 v57, 2, v43
	global_load_dword v56, v57, s[14:15]
	s_waitcnt vmcnt(0)
	v_lshlrev_b32_e32 v22, 3, v45
	v_alignbit_b32 v23, v13, v12, v22
	v_alignbit_b32 v24, v14, v13, v22
	v_alignbit_b32 v25, v15, v14, v22
	v_alignbit_b32 v26, v16, v15, v22
	v_alignbit_b32 v27, v17, v16, v22
	v_alignbit_b32 v28, v18, v17, v22
	v_alignbit_b32 v29, v19, v18, v22
	v_alignbit_b32 v30, v20, v19, v22
	v_alignbit_b32 v31, v21, v20, v22
	v_and_b32_e32 v47, 0xffff, v23
	v_mov_b32 v48, v24
	v_mov_b32 v49, v25
	v_mov_b32 v50, v26
	v_mov_b32 v51, v27
	v_mov_b32 v52, v28
	v_mov_b32 v53, v29
	v_mov_b32 v54, v30
	v_mov_b32 v55, v31
	v_xor_b32_e32 v33, v33, v58
	v_xor_b32_e32 v34, v34, v58
	v_xor_b32_e32 v35, v35, v58
	v_xor_b32_e32 v36, v36, v58
	v_xor_b32_e32 v37, v37, v58
	v_xor_b32_e32 v38, v38, v58
	v_xor_b32_e32 v39, v39, v58
	v_xor_b32_e32 v40, v40, v58
	v_xor_b32_e32 v48, v48, v58
	v_xor_b32_e32 v49, v49, v58
	v_xor_b32_e32 v50, v50, v58
	v_xor_b32_e32 v51, v51, v58
	v_xor_b32_e32 v52, v52, v58
	v_xor_b32_e32 v53, v53, v58
	v_xor_b32_e32 v54, v54, v58
	v_xor_b32_e32 v55, v55, v58
	v_mov_b32 v59, 0
	v_mul_i32_i24_sdwa v60, v33, v48 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v61, v33, v48 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v62, v33, v48 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v63, v33, v48 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v60, v60, v61, v62
	v_add3_u32 v59, v59, v60, v63
	v_mul_i32_i24_sdwa v60, v34, v49 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v61, v34, v49 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v62, v34, v49 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v63, v34, v49 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v60, v60, v61, v62
	v_add3_u32 v59, v59, v60, v63
	v_mul_i32_i24_sdwa v60, v35, v50 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v61, v35, v50 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v62, v35, v50 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v63, v35, v50 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v60, v60, v61, v62
	v_add3_u32 v59, v59, v60, v63
	v_mul_i32_i24_sdwa v60, v36, v51 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v61, v36, v51 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v62, v36, v51 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v63, v36, v51 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v60, v60, v61, v62
	v_add3_u32 v59, v59, v60, v63
	v_mul_i32_i24_sdwa v60, v37, v52 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v61, v37, v52 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v62, v37, v52 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v63, v37, v52 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v60, v60, v61, v62
	v_add3_u32 v59, v59, v60, v63
	v_mul_i32_i24_sdwa v60, v38, v53 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v61, v38, v53 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v62, v38, v53 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v63, v38, v53 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v60, v60, v61, v62
	v_add3_u32 v59, v59, v60, v63
	v_mul_i32_i24_sdwa v60, v39, v54 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v61, v39, v54 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v62, v39, v54 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v63, v39, v54 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v60, v60, v61, v62
	v_add3_u32 v59, v59, v60, v63
	v_mul_i32_i24_sdwa v60, v40, v55 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v61, v40, v55 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v62, v40, v55 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v63, v40, v55 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v60, v60, v61, v62
	v_add3_u32 v59, v59, v60, v63
	v_mad_u32_u24 v64, v41, 1, v56
	v_lshlrev_b32_e32 v64, 7, v64
	v_mad_u32_u24 v65, v64, -1, v59
	v_mad_u32_u24 v65, v65, 1, -524288
	v_cvt_f32_i32_e32 v65, v65
	v_cvt_f32_f16_e32 v32, v32
	v_cvt_f32_f16_e32 v47, v47
	v_mul_f32_e32 v66, v32, v47
	v_mul_f32_e32 v66, v66, v65
	v_add_f32_e32 v6, v6, v66
	s_add_u32 s24, s24, 1
	s_cmp_lt_u32 s24, s21
	s_cbranch_scc1 Lloop
	v_mad_u32_u24 v7, v3, v5, v2
	v_lshlrev_b32_e32 v7, 2, v7
	global_store_dword v7, v6, s[16:17]
	s_endpgm

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_sdwagemm
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 56
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 1
		.amdhsa_next_free_vgpr 67
		.amdhsa_next_free_sgpr 25
		.amdhsa_reserve_vcc 0
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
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
	.size	k_sdwagemm, .Lfunc_end0-k_sdwagemm
	.set k_sdwagemm.num_vgpr, 67
	.set k_sdwagemm.num_agpr, 0
	.set k_sdwagemm.numbered_sgpr, 25
	.set k_sdwagemm.num_named_barrier, 0
	.set k_sdwagemm.private_seg_size, 0
	.set k_sdwagemm.uses_vcc, 0
	.set k_sdwagemm.uses_flat_scratch, 0
	.set k_sdwagemm.has_dyn_sized_stack, 0
	.set k_sdwagemm.has_recursion, 0
	.set k_sdwagemm.has_indirect_call, 0
	.text
	.p2alignl 6, 3214868480
	.fill 48, 4, 3214868480
	.section	".note.GNU-stack","",@progbits
	.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .actual_access:  read_only
        .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         8
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         16
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  read_only
        .address_space:  global
        .offset:         24
        .size:           8
        .value_kind:     global_buffer
      - .actual_access:  write_only
        .address_space:  global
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
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 56
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           k_sdwagemm
    .private_segment_fixed_size: 0
    .sgpr_count:     25
    .sgpr_spill_count: 0
    .symbol:         k_sdwagemm.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     67
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1010
amdhsa.version:
  - 1
  - 2
...
	.end_amdgpu_metadata
