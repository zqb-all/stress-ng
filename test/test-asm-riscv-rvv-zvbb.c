/*
 * Copyright (C) 2026 Colin Ian King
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
#include <riscv_vector.h>
#include <stdint.h>
#include <stddef.h>

/*
 *  Probe that the compiler supports the RVV Zvbb (vector basic
 *  bit-manipulation) intrinsics used by the stress-rvv zvbb method:
 *  vandn, vbrev and vclz. Compiled with a Zvbb-enabled -march by the
 *  Makefile.
 */
static int rvv_zvbb(
	const uint32_t *a,
	const uint32_t *b,
	uint32_t *r,
	size_t n)
{
	size_t i, vl;

	for (i = 0; n > 0; n -= vl, i += vl) {
		vl = __riscv_vsetvl_e32m8(n);
		vuint32m8_t va = __riscv_vle32_v_u32m8(a + i, vl);
		vuint32m8_t vb = __riscv_vle32_v_u32m8(b + i, vl);
		vuint32m8_t vc = __riscv_vandn_vv_u32m8(va, vb, vl);
		vc = __riscv_vbrev_v_u32m8(vc, vl);
		vuint32m8_t vz = __riscv_vclz_v_u32m8(vb, vl);
		vc = __riscv_vxor_vv_u32m8(vc, vz, vl);
		__riscv_vse32_v_u32m8(r + i, vc, vl);
	}
	return 0;
}

int main(void)
{
	uint32_t a[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
	uint32_t b[8] = { 8, 7, 6, 5, 4, 3, 2, 1 };
	uint32_t r[8];

	return rvv_zvbb(a, b, r, 8);
}
