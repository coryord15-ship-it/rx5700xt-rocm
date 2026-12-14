	.text
	.globl	dot4_leaf
	.type	dot4_leaf,@function
dot4_leaf:
	v_dot4_i32_i8 v0, v0, v1, v2
	s_setpc_b64 s[30:31]
.Lleaf_end:
	.size	dot4_leaf, .Lleaf_end-dot4_leaf
