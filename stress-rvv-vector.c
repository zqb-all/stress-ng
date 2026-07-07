/*
 * Copyright (C) 2026 Colin Ian King.
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License
 * as published by the Free Software Foundation; either version 2
 * of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301, USA.
 *
 */

/*
 *  RISC-V Vector (RVV 1.0) method implementations for stress-rvv.
 *
 *  This translation unit is compiled with a vector-enabled -march (see the
 *  stress-rvv-vector.o rule in the Makefile) so that the RVV intrinsics below
 *  emit real vector instructions regardless of the -march used for the rest
 *  of the build. It is kept separate from stress-rvv.c specifically so the
 *  always-available scalar reference methods there stay scalar and remain
 *  safe to execute on cores without the V extension; the vector methods here
 *  are only ever called after a run-time hwprobe capability check.
 */
#include "core-arch.h"

#if defined(STRESS_ARCH_RISCV) &&	\
    defined(HAVE_RISCV_VECTOR_H)

#include <riscv_vector.h>
#include <stdint.h>
#include <stddef.h>

/* input/output buffers, defined in stress-rvv.c */
extern uint32_t stress_rvv_a[];
extern uint32_t stress_rvv_b[];
extern uint32_t stress_rvv_r[];
extern const size_t stress_rvv_elements;

/*
 *  stress_rvv_vec_add()
 *	scalable vector element-wise add via a vsetvl striped loop
 */
void stress_rvv_vec_add(void)
{
	size_t n = stress_rvv_elements, i = 0, vl;

	for (; n > 0; n -= vl, i += vl) {
		vl = __riscv_vsetvl_e32m8(n);
		vuint32m8_t va = __riscv_vle32_v_u32m8(stress_rvv_a + i, vl);
		vuint32m8_t vb = __riscv_vle32_v_u32m8(stress_rvv_b + i, vl);
		vuint32m8_t vc = __riscv_vadd_vv_u32m8(va, vb, vl);
		__riscv_vse32_v_u32m8(stress_rvv_r + i, vc, vl);
	}
}

/*
 *  stress_rvv_vec_mul()
 *	scalable vector element-wise multiply
 */
void stress_rvv_vec_mul(void)
{
	size_t n = stress_rvv_elements, i = 0, vl;

	for (; n > 0; n -= vl, i += vl) {
		vl = __riscv_vsetvl_e32m8(n);
		vuint32m8_t va = __riscv_vle32_v_u32m8(stress_rvv_a + i, vl);
		vuint32m8_t vb = __riscv_vle32_v_u32m8(stress_rvv_b + i, vl);
		vuint32m8_t vc = __riscv_vmul_vv_u32m8(va, vb, vl);
		__riscv_vse32_v_u32m8(stress_rvv_r + i, vc, vl);
	}
}

/*
 *  stress_rvv_vec_reduce()
 *	scalable vector sum reduction, result broadcast into the buffer
 */
void stress_rvv_vec_reduce(void)
{
	size_t n = stress_rvv_elements, i = 0, vl;
	uint32_t sum;
	vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0, __riscv_vsetvl_e32m1(1));

	for (; n > 0; n -= vl, i += vl) {
		vl = __riscv_vsetvl_e32m8(n);
		vuint32m8_t va = __riscv_vle32_v_u32m8(stress_rvv_a + i, vl);
		vsum = __riscv_vredsum_vs_u32m8_u32m1(va, vsum, vl);
	}
	sum = __riscv_vmv_x_s_u32m1_u32(vsum);

	for (n = stress_rvv_elements, i = 0; n > 0; n -= vl, i += vl) {
		vl = __riscv_vsetvl_e32m8(n);
		vuint32m8_t vb = __riscv_vmv_v_x_u32m8(sum, vl);
		__riscv_vse32_v_u32m8(stress_rvv_r + i, vb, vl);
	}
}

#if defined(HAVE_RISCV_VECTOR_ZVBB)
/*
 *  stress_rvv_vec_zvbb()
 *	Zvbb vector bit-manipulation: and-not, bit-reverse and
 *	count-leading-zeros combined into the result
 */
void stress_rvv_vec_zvbb(void)
{
	size_t n = stress_rvv_elements, i = 0, vl;

	for (; n > 0; n -= vl, i += vl) {
		vl = __riscv_vsetvl_e32m8(n);
		vuint32m8_t va = __riscv_vle32_v_u32m8(stress_rvv_a + i, vl);
		vuint32m8_t vb = __riscv_vle32_v_u32m8(stress_rvv_b + i, vl);
		vuint32m8_t vc = __riscv_vandn_vv_u32m8(va, vb, vl);
		vc = __riscv_vbrev_v_u32m8(vc, vl);
		vuint32m8_t vz = __riscv_vclz_v_u32m8(vb, vl);
		vc = __riscv_vxor_vv_u32m8(vc, vz, vl);
		__riscv_vse32_v_u32m8(stress_rvv_r + i, vc, vl);
	}
}
#endif

#endif
