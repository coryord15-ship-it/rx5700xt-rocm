	.amdgcn_target "amdgcn-amd-amdhsa--gfx1010"
	.amdhsa_code_object_version 6
	.text
	.protected	k_sdwablk
	.globl	k_sdwablk
	.p2align	8
	.type	k_sdwablk,@function
k_sdwablk:
	s_load_dwordx16 s[8:23], s[4:5], 0x0
	v_mov_b32 v1, s6
	v_mad_u32_u24 v1, v1, 256, v0
	v_lshlrev_b32_e32 v2, 5, v1
	v_lshlrev_b32_e32 v3, 2, v1
	s_waitcnt lgkmcnt(0)
	global_load_dwordx4 v[10:13], v2, s[8:9] offset:0
	global_load_dwordx4 v[14:17], v2, s[8:9] offset:16
	global_load_dwordx4 v[18:21], v2, s[10:11] offset:0
	global_load_dwordx4 v[22:25], v2, s[10:11] offset:16
	global_load_dword v26, v3, s[12:13]
	global_load_dword v27, v3, s[14:15]
	s_waitcnt vmcnt(0)
	v_mov_b32 v4, 0x80808080
	v_xor_b32_e32 v10, v10, v4
	v_xor_b32_e32 v11, v11, v4
	v_xor_b32_e32 v12, v12, v4
	v_xor_b32_e32 v13, v13, v4
	v_xor_b32_e32 v14, v14, v4
	v_xor_b32_e32 v15, v15, v4
	v_xor_b32_e32 v16, v16, v4
	v_xor_b32_e32 v17, v17, v4
	v_xor_b32_e32 v18, v18, v4
	v_xor_b32_e32 v19, v19, v4
	v_xor_b32_e32 v20, v20, v4
	v_xor_b32_e32 v21, v21, v4
	v_xor_b32_e32 v22, v22, v4
	v_xor_b32_e32 v23, v23, v4
	v_xor_b32_e32 v24, v24, v4
	v_xor_b32_e32 v25, v25, v4
	v_mov_b32 v28, 0
	v_mul_i32_i24_sdwa v29, v10, v18 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v10, v18 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v10, v18 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v10, v18 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v11, v19 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v11, v19 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v11, v19 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v11, v19 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v12, v20 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v12, v20 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v12, v20 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v12, v20 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v13, v21 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v13, v21 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v13, v21 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v13, v21 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v14, v22 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v14, v22 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v14, v22 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v14, v22 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v15, v23 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v15, v23 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v15, v23 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v15, v23 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v16, v24 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v16, v24 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v16, v24 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v16, v24 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mul_i32_i24_sdwa v29, v17, v25 dst_sel:DWORD src0_sel:BYTE_0 src1_sel:BYTE_0
	v_mul_i32_i24_sdwa v30, v17, v25 dst_sel:DWORD src0_sel:BYTE_1 src1_sel:BYTE_1
	v_mul_i32_i24_sdwa v31, v17, v25 dst_sel:DWORD src0_sel:BYTE_2 src1_sel:BYTE_2
	v_mul_i32_i24_sdwa v32, v17, v25 dst_sel:DWORD src0_sel:BYTE_3 src1_sel:BYTE_3
	v_add3_u32 v29, v29, v30, v31
	v_add3_u32 v28, v28, v29, v32
	v_mad_u32_u24 v33, v26, 1, v27
	v_lshlrev_b32_e32 v33, 7, v33
	v_mad_u32_u24 v34, v33, -1, v28
	v_mad_u32_u24 v34, v34, 1, -524288
	global_store_dword v3, v34, s[16:17]
	global_store_dword v3, v28, s[18:19]
	s_endpgm

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel k_sdwablk
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 48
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
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 35
		.amdhsa_next_free_sgpr 24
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
	.size	k_sdwablk, .Lfunc_end0-k_sdwablk
	.set k_sdwablk.num_vgpr, 35
	.set k_sdwablk.num_agpr, 0
	.set k_sdwablk.numbered_sgpr, 24
	.set k_sdwablk.num_named_barrier, 0
	.set k_sdwablk.private_seg_size, 0
	.set k_sdwablk.uses_vcc, 0
	.set k_sdwablk.uses_flat_scratch, 0
	.set k_sdwablk.has_dyn_sized_stack, 0
	.set k_sdwablk.has_recursion, 0
	.set k_sdwablk.has_indirect_call, 0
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
      - .actual_access:  write_only
        .address_space:  global
        .offset:         40
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 0
    .kernarg_segment_align: 8
    .kernarg_segment_size: 48
    .language:       OpenCL C
    .language_version:
      - 2
      - 0
    .max_flat_workgroup_size: 256
    .name:           k_sdwablk
    .private_segment_fixed_size: 0
    .sgpr_count:     24
    .sgpr_spill_count: 0
    .symbol:         k_sdwablk.kd
    .uniform_work_group_size: 1
    .uses_dynamic_stack: false
    .vgpr_count:     35
    .vgpr_spill_count: 0
    .wavefront_size: 32
    .workgroup_processor_mode: 1
amdhsa.target:   amdgcn-amd-amdhsa--gfx1010
amdhsa.version:
  - 1
  - 2
...
	.end_amdgpu_metadata
