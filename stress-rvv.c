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
#include "stress-ng.h"
#include "core-arch.h"
#include "core-asm-riscv.h"
#include "core-builtin.h"
#include "core-mwc.h"
#include "core-setting.h"
#include "core-signal.h"
#include "core-time.h"

#if defined(STRESS_ARCH_RISCV) &&	\
    defined(HAVE_RISCV_VECTOR_H)
#define HAVE_STRESS_RVV	(1)
#endif

static const stress_help_t help[] = {
	{ NULL,	"rvv N",	 "start N workers performing RISC-V vector ops" },
	{ NULL,	"rvv-method M",	 "specify specific RISC-V vector method to exercise" },
	{ NULL,	"rvv-ops N",	 "stop after N rvv bogo operations" },
	{ NULL,	NULL,		 NULL }
};

/* number of 32-bit elements exercised per method invocation */
#define RVV_ELEMENTS	(4096)

#if defined(HAVE_STRESS_RVV)

/*
 *  Input/output buffers, shared with the vector methods in
 *  stress-rvv-vector.c (which is compiled with a vector-enabled -march).
 *  They are deliberately not static so that translation unit can reference
 *  them; stress_rvv_elements carries the element count across the boundary.
 */
uint32_t stress_rvv_a[RVV_ELEMENTS];
uint32_t stress_rvv_b[RVV_ELEMENTS];
uint32_t stress_rvv_r[RVV_ELEMENTS];
const size_t stress_rvv_elements = RVV_ELEMENTS;

/* vector method implementations, see stress-rvv-vector.c */
extern void stress_rvv_vec_add(void);
extern void stress_rvv_vec_mul(void);
extern void stress_rvv_vec_reduce(void);
#if defined(HAVE_RISCV_VECTOR_ZVBB)
extern void stress_rvv_vec_zvbb(void);
#endif

typedef void (*stress_rvv_func_t)(void);

typedef struct {
	const char *name;			/* method name */
	const stress_rvv_func_t rvv_func;	/* method function */
	bool (*rvv_capable_func)(void);		/* runtime capability probe */
} stress_rvv_method_t;

typedef struct {
	stress_metrics_t metrics;
	uint32_t checksum;
	bool rvv_capable;
	bool checksum_set;
} stress_rvv_data_t;

static bool rvv_checksum_okay;
static bool rvv_vector_capable;
static stress_args_t *rvv_args;

/*
 *  stress_rvv_checksum()
 *	fold the result buffer into a 32-bit checksum for verification
 */
static uint32_t stress_rvv_checksum(void)
{
	register size_t i;
	register uint32_t sum = 0;

	for (i = 0; i < RVV_ELEMENTS; i++)
		sum = shim_rol32(sum) ^ stress_rvv_r[i];
	return sum;
}

/*
 *  Runtime capability probes, backed by RISC-V hwprobe. rvv_vector_capable
 *  is set as a side-effect so the stressor can report whether any real
 *  vector method ran.
 */
static bool stress_rvv_v_capable(void)
{
	if (stress_asm_riscv_has_ext(RISCV_HWPROBE_IMA_V)) {
		rvv_vector_capable = true;
		return true;
	}
	return false;
}

#if defined(HAVE_RISCV_VECTOR_ZVBB) &&	\
    defined(RISCV_HWPROBE_EXT_ZVBB)
static bool stress_rvv_zvbb_capable(void)
{
	if (stress_asm_riscv_has_ext(RISCV_HWPROBE_IMA_V | RISCV_HWPROBE_EXT_ZVBB)) {
		rvv_vector_capable = true;
		return true;
	}
	return false;
}
#endif

static bool stress_rvv_always_capable(void)
{
	return true;
}

/* ---- scalar reference methods (always available) ---- */

/*
 *  stress_rvv_add_scalar()
 *	scalar element-wise add, the portable baseline
 */
static void stress_rvv_add_scalar(void)
{
	register size_t i;

	for (i = 0; i < RVV_ELEMENTS; i++)
		stress_rvv_r[i] = stress_rvv_a[i] + stress_rvv_b[i];
}

/*
 *  stress_rvv_mul_scalar()
 *	scalar element-wise multiply
 */
static void stress_rvv_mul_scalar(void)
{
	register size_t i;

	for (i = 0; i < RVV_ELEMENTS; i++)
		stress_rvv_r[i] = stress_rvv_a[i] * stress_rvv_b[i];
}

/*
 *  stress_rvv_reduce_scalar()
 *	scalar sum reduction broadcast into the result buffer
 */
static void stress_rvv_reduce_scalar(void)
{
	register size_t i;
	register uint32_t sum = 0;

	for (i = 0; i < RVV_ELEMENTS; i++)
		sum += stress_rvv_a[i];
	for (i = 0; i < RVV_ELEMENTS; i++)
		stress_rvv_r[i] = sum;
}

static void stress_rvv_all(void);

/*
 *  Method table. Index 0 is "all". Scalar reference methods are always
 *  capable; vector methods are gated by their hwprobe capability probe
 *  and skipped at runtime on cores without the required extension.
 */
static const stress_rvv_method_t stress_rvv_methods[] = {
	{ "all",		stress_rvv_all,		stress_rvv_always_capable },
	{ "add-scalar",		stress_rvv_add_scalar,	stress_rvv_always_capable },
	{ "mul-scalar",		stress_rvv_mul_scalar,	stress_rvv_always_capable },
	{ "reduce-scalar",	stress_rvv_reduce_scalar, stress_rvv_always_capable },
	{ "add-vv",		stress_rvv_vec_add,	stress_rvv_v_capable },
	{ "mul-vv",		stress_rvv_vec_mul,	stress_rvv_v_capable },
	{ "reduce-vv",		stress_rvv_vec_reduce,	stress_rvv_v_capable },
#if defined(HAVE_RISCV_VECTOR_ZVBB) &&	\
    defined(RISCV_HWPROBE_EXT_ZVBB)
	{ "zvbb",		stress_rvv_vec_zvbb,	stress_rvv_zvbb_capable },
#endif
};

static stress_rvv_data_t stress_rvv_data[SIZEOF_ARRAY(stress_rvv_methods)];

/*
 *  stress_rvv_group()
 *	map a method index to the group of methods it should be
 *	cross-checked against. The add / mul / reduce methods compute the
 *	same result whether scalar or vector, so each vector method shares a
 *	checksum with its scalar reference. Returns the canonical group index
 *	(the scalar variant), or the method's own index if it has no peer.
 */
static size_t stress_rvv_group(const size_t n)
{
	const char *name = stress_rvv_methods[n].name;

	if (strncmp(name, "add", 3) == 0)
		return 1;	/* add-scalar */
	if (strncmp(name, "mul", 3) == 0)
		return 2;	/* mul-scalar */
	if (strncmp(name, "reduce", 6) == 0)
		return 3;	/* reduce-scalar */
	return n;		/* zvbb: no scalar peer, self-group */
}

/*
 *  stress_rvv_exercise()
 *	run one method, time it, and verify its checksum against the
 *	first result seen for its group
 */
static void stress_rvv_exercise(stress_args_t *args, const size_t n)
{
	const stress_rvv_method_t *const method = &stress_rvv_methods[n];
	const size_t group = stress_rvv_group(n);
	stress_rvv_data_t *const data = &stress_rvv_data[n];
	stress_rvv_data_t *const gdata = &stress_rvv_data[group];
	uint32_t checksum;
	double t;

	t = stress_time_now();
	method->rvv_func();
	data->metrics.duration += stress_time_now() - t;
	data->metrics.count += (double)RVV_ELEMENTS;

	checksum = stress_rvv_checksum();
	if (!gdata->checksum_set) {
		gdata->checksum = checksum;
		gdata->checksum_set = true;
	} else if (checksum != gdata->checksum) {
		pr_fail("%s: %s checksum mismatch, got 0x%8.8" PRIx32
			", expected 0x%8.8" PRIx32 "\n",
			args->name, method->name, checksum, gdata->checksum);
		rvv_checksum_okay = false;
	}
	stress_bogo_inc(args);
}

/*
 *  stress_rvv_all()
 *	run every capable method, skipping vector methods the current
 *	core does not support
 */
static void stress_rvv_all(void)
{
	size_t i;

	for (i = 1; i < SIZEOF_ARRAY(stress_rvv_methods); i++) {
		if (stress_rvv_data[i].rvv_capable)
			stress_rvv_exercise(rvv_args, i);
	}
}

/*
 *  stress_rvv()
 *	stress RISC-V vector (RVV 1.0) operations
 */
static int stress_rvv(stress_args_t *args)
{
	size_t i, rvv_method = 0;

	stress_signal_catch_sigill();

	rvv_args = args;
	rvv_checksum_okay = true;
	rvv_vector_capable = false;

	stress_mwc_seed_set(0x172fb3ea, 0xd9c02f73);
	stress_uint8rnd4((uint8_t *)stress_rvv_a, sizeof(stress_rvv_a));
	stress_uint8rnd4((uint8_t *)stress_rvv_b, sizeof(stress_rvv_b));

	(void)stress_setting_get("rvv-method", &rvv_method);

	(void)shim_memset(stress_rvv_data, 0, sizeof(stress_rvv_data));
	for (i = 0; i < SIZEOF_ARRAY(stress_rvv_methods); i++)
		stress_rvv_data[i].rvv_capable = stress_rvv_methods[i].rvv_capable_func();

	if (!stress_rvv_data[rvv_method].rvv_capable) {
		if (stress_instance_zero(args))
			pr_inf_skip("%s: rvv method '%s' not available on this "
				"processor, skipping stressor\n",
				args->name, stress_rvv_methods[rvv_method].name);
		return EXIT_NO_RESOURCE;
	}

	if ((!rvv_vector_capable) && stress_instance_zero(args))
		pr_inf("%s: no RISC-V vector extension available, using scalar "
			"reference methods\n", args->name);

	stress_proc_state_set(args->name, STRESS_STATE_SYNC_WAIT);
	stress_sync_start_wait(args);
	stress_proc_state_set(args->name, STRESS_STATE_RUN);

	do {
		if (rvv_method)
			stress_rvv_exercise(args, rvv_method);
		else
			stress_rvv_all();
	} while (rvv_checksum_okay && stress_continue(args));

	stress_proc_state_set(args->name, STRESS_STATE_DEINIT);

	for (i = 1; i < SIZEOF_ARRAY(stress_rvv_methods); i++) {
		if (stress_rvv_data[i].rvv_capable &&
		    (stress_rvv_data[i].metrics.count > 0.0)) {
			char buf[64];
			const double rate = stress_rvv_data[i].metrics.duration > 0.0 ?
				stress_rvv_data[i].metrics.count / stress_rvv_data[i].metrics.duration : 0.0;

			(void)snprintf(buf, sizeof(buf), "%s ops per sec", stress_rvv_methods[i].name);
			stress_metrics_set(args, buf, rate, STRESS_METRIC_HARMONIC_MEAN);
		}
	}

	return rvv_checksum_okay ? EXIT_SUCCESS : EXIT_FAILURE;
}

static const char *stress_rvv_method(const size_t i)
{
	return (i < SIZEOF_ARRAY(stress_rvv_methods)) ? stress_rvv_methods[i].name : NULL;
}

static const stress_opt_t opts[] = {
	{ OPT_rvv_method, "rvv-method", TYPE_ID_SIZE_T_METHOD, 0, 0, stress_rvv_method },
	END_OPT,
};

const stressor_info_t stress_rvv_info = {
	.stressor = stress_rvv,
	.classifier = CLASS_CPU | CLASS_INTEGER | CLASS_COMPUTE | CLASS_VECTOR,
	.opts = opts,
	.verify = VERIFY_ALWAYS,
	.help = help,
};

#else

static const stress_opt_t opts[] = {
	{ OPT_rvv_method, "rvv-method", TYPE_ID_SIZE_T_METHOD, 0, 0, NULL },
	END_OPT,
};

const stressor_info_t stress_rvv_info = {
	.stressor = stress_unimplemented,
	.classifier = CLASS_CPU | CLASS_INTEGER | CLASS_COMPUTE | CLASS_VECTOR,
	.opts = opts,
	.verify = VERIFY_ALWAYS,
	.help = help,
	.unimplemented_reason = "built without RISC-V vector (RVV) support"
};

#endif
