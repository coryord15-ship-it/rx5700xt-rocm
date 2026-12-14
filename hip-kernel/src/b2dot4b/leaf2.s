	.text
	.globl	dot2_leaf
	.type	dot2_leaf,@function
dot2_leaf:
	v_dot2_i32_i16 v0, v0, v1, v2
	s_setpc_b64 s[30:31]
.Lleaf_end:
	.size	dot2_leaf, .Lleaf_end-dot2_leaf
