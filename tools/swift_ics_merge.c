/* swift_ics_merge.c
 *
 * Merge multiple SWIFT HDF5 IC files into one output file, with optional
 * per-file particle type remapping.
 *
 * MPI parallelism strategy (same as swift_ics_filter):
 *   Reading  — all ranks open each input file independently (serial HDF5).
 *              Each rank reads only its slice [rank*N/n_ranks, ...) via
 *              H5Sselect_hyperslab.  No parallel HDF5 required.
 *   Writing  — rank 0 creates the output file and pre-sized datasets.
 *              Ranks write their slice one at a time (token-passing +
 *              MPI_Barrier).  Correct without parallel HDF5.
 *
 * Compile (serial):
 *   gcc -O2 -o swift_ics_merge swift_ics_merge.c -lhdf5 -lm
 *
 * Compile (MPI):
 *   mpicc -DUSE_MPI -O2 -o swift_ics_merge swift_ics_merge.c -lhdf5 -lm
 */

#ifdef USE_MPI
#  include <mpi.h>
#endif
#include <hdf5.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#define MAX_INPUTS      32
#define MAX_PART_TYPES   6
#define MAX_DATASETS    32
#define MAX_DIMS         8
#define NAME_LEN       256

static int g_rank = 0, g_size = 1;
static int g_reindex = 0;   /* -reindex flag: assign globally unique sequential IDs */
#define PRINT0(...) do { if (g_rank == 0) printf(__VA_ARGS__); } while(0)

/* ================================================================
 * Data structures
 *
 * NOTE: DSDesc intentionally stores NO hid_t.  The struct is broadcast
 * via MPI_Bcast as raw bytes; HDF5 handles are process-local and must
 * not be sent to other ranks.  Types are re-obtained from open files
 * at read/write time.
 * ================================================================ */

/* Metadata for one dataset within a PartType group */
typedef struct {
    char    name[NAME_LEN];
    int     ndim;
    hsize_t dims[MAX_DIMS];   /* dims[0] = n_particles */
    size_t  esz;              /* bytes per particle row (for malloc) */
} DSDesc;

/* One contributing (input-file, src-PartType) pair */
typedef struct {
    char    path[1024];
    int     src_type;         /* PartType index in the input file */
    hsize_t np;               /* particle count of this type in this file */
    int     n_ds;
    DSDesc  ds[MAX_DATASETS];
} Source;

/* Per-output-PartType merge plan */
typedef struct {
    int     n_src;
    Source  src[MAX_INPUTS];  /* sources contributing to this output type */
    hsize_t total_np;
} OutPlan;

/* Input file specification */
typedef struct {
    char path[1024];
    int  remap;   /* -1 = keep original types; 0-5 = coerce all to this type */
} InputSpec;

static InputSpec g_inputs[MAX_INPUTS];
static int       g_n_inputs = 0;
static char      g_outfile[1024] = "";
static OutPlan   g_plan[MAX_PART_TYPES];   /* global; in BSS, not stack */

/* ================================================================
 * HDF5 attribute utilities
 * ================================================================ */
static herr_t copy_one_attr_cb(hid_t src_loc, const char *name,
                                const H5A_info_t *info, void *opdata)
{
    (void)info;
    hid_t dst_loc = *(hid_t *)opdata;
    hid_t attr  = H5Aopen(src_loc, name, H5P_DEFAULT);
    hid_t space = H5Aget_space(attr);
    hid_t type  = H5Aget_type(attr);
    hssize_t nelem = H5Sget_simple_extent_npoints(space);
    if (nelem < 1) nelem = 1;
    void *buf = malloc((size_t)nelem * H5Tget_size(type));
    H5Aread(attr, type, buf);
    if (H5Aexists(dst_loc, name) > 0) H5Adelete(dst_loc, name);
    hid_t da = H5Acreate2(dst_loc, name, type, space,
                           H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(da, type, buf);
    free(buf);
    H5Aclose(da); H5Tclose(type); H5Sclose(space); H5Aclose(attr);
    return 0;
}

static void copy_all_attrs(hid_t src, hid_t dst)
{
    H5Aiterate2(src, H5_INDEX_NAME, H5_ITER_NATIVE, NULL,
                copy_one_attr_cb, &dst);
}

/* Copy a whole group (attributes only, no sub-objects) */
static void copy_attr_group(hid_t fin, hid_t fout, const char *gname)
{
    if (H5Lexists(fin, gname, H5P_DEFAULT) <= 0) return;
    hid_t sg = H5Gopen2(fin,  gname, H5P_DEFAULT);
    hid_t dg = H5Gcreate2(fout, gname,
                           H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    copy_all_attrs(sg, dg);
    H5Gclose(dg); H5Gclose(sg);
}

/* ================================================================
 * Dataset name discovery via H5Literate
 * ================================================================ */
typedef struct { char names[MAX_DATASETS][NAME_LEN]; int count; } NameList;

static herr_t collect_names_cb(hid_t loc, const char *name,
                                const H5L_info_t *info, void *opdata)
{
    (void)info;
    NameList *nl = (NameList *)opdata;
    if (nl->count >= MAX_DATASETS) return 0;
    H5O_type_t otype;
#if H5_VERSION_GE(1,12,0)
    H5O_info2_t oi;
    H5Oget_info_by_name(loc, name, &oi, H5O_INFO_BASIC, H5P_DEFAULT);
    otype = oi.type;
#else
    H5O_info_t oi;
    H5Oget_info_by_name(loc, name, &oi, H5P_DEFAULT);
    otype = oi.type;
#endif
    if (otype == H5O_TYPE_DATASET) {
        strncpy(nl->names[nl->count], name, NAME_LEN - 1);
        nl->count++;
    }
    return 0;
}

/* Fill DSDesc array from an open PartType group.  Returns dataset count. */
static int discover_datasets(hid_t grp, DSDesc ds_out[], int max_ds)
{
    NameList nl; nl.count = 0;
    H5Literate(grp, H5_INDEX_NAME, H5_ITER_NATIVE, NULL,
               collect_names_cb, &nl);
    int n = 0;
    for (int i = 0; i < nl.count && n < max_ds; i++) {
        hid_t ds  = H5Dopen2(grp, nl.names[i], H5P_DEFAULT);
        if (ds < 0) continue;
        hid_t fsp = H5Dget_space(ds);
        hid_t tp  = H5Dget_type(ds);
        hid_t ntp = H5Tget_native_type(tp, H5T_DIR_ASCEND);
        DSDesc *d = &ds_out[n++];
        strncpy(d->name, nl.names[i], NAME_LEN - 1);
        d->ndim = H5Sget_simple_extent_ndims(fsp);
        H5Sget_simple_extent_dims(fsp, d->dims, NULL);
        d->esz = H5Tget_size(ntp);
        for (int k = 1; k < d->ndim; k++) d->esz *= (size_t)d->dims[k];
        H5Tclose(ntp); H5Tclose(tp); H5Sclose(fsp); H5Dclose(ds);
    }
    return n;
}

/* ================================================================
 * Scan one input file → populate g_plan (rank 0 only)
 * ================================================================ */
static void scan_input(int idx)
{
    const InputSpec *sp = &g_inputs[idx];
    hid_t fin = H5Fopen(sp->path, H5F_ACC_RDONLY, H5P_DEFAULT);
    if (fin < 0) {
        fprintf(stderr, "ERROR: cannot open input file: %s\n", sp->path);
        exit(1);
    }

    unsigned npart[MAX_PART_TYPES] = {0};
    hid_t hg = H5Gopen2(fin, "Header", H5P_DEFAULT);
    if (hg < 0) {
        fprintf(stderr, "ERROR: no Header group in %s\n", sp->path);
        exit(1);
    }
    hid_t at = H5Aopen(hg, "NumPart_Total", H5P_DEFAULT);
    H5Aread(at, H5T_NATIVE_UINT, npart);
    H5Aclose(at); H5Gclose(hg);

    for (int t = 0; t < MAX_PART_TYPES; t++) {
        if (npart[t] == 0) continue;
        char pt[32]; snprintf(pt, sizeof(pt), "PartType%d", t);
        if (H5Lexists(fin, pt, H5P_DEFAULT) <= 0) continue;
        hid_t grp = H5Gopen2(fin, pt, H5P_DEFAULT);

        int out_t = (sp->remap >= 0) ? sp->remap : t;
        OutPlan *op = &g_plan[out_t];
        if (op->n_src >= MAX_INPUTS) {
            fprintf(stderr, "ERROR: too many sources for PartType%d\n", out_t);
            exit(1);
        }
        Source *src = &op->src[op->n_src++];
        strncpy(src->path, sp->path, sizeof(src->path) - 1);
        src->src_type = t;
        src->np       = (hsize_t)npart[t];
        src->n_ds     = discover_datasets(grp, src->ds, MAX_DATASETS);
        op->total_np += src->np;

        H5Gclose(grp);
    }
    H5Fclose(fin);
}

/* ================================================================
 * Usage
 * ================================================================ */
static void usage(const char *prog)
{
    if (g_rank != 0) exit(1);
    printf(
        "swift_ics_merge -- merge SWIFT HDF5 IC files with optional type remapping\n"
        "\n"
        "Usage:\n"
        "  %s -o OUTPUT.hdf5 FILE1.hdf5[:TYPE] [FILE2.hdf5[:TYPE] ...]\n"
        "\n"
        "Options:\n"
        "  -o FILE        Output HDF5 file\n"
        "  FILE[:TYPE]    Input file.  Optional :TYPE (0-5) remaps all particles\n"
        "                 from that file to PartTypeTYPE in the output.  Without\n"
        "                 :TYPE each PartType is preserved under its original index.\n"
        "  -reindex       Assign new globally unique sequential ParticleIDs\n"
        "                 (0, 1, 2, ...) instead of copying IDs from source files.\n"
        "                 Required when merging files from different resolution grids\n"
        "                 whose original IDs may collide.  Output IDs are uint64.\n"
        "  -h, --help     Show this help and exit\n"
        "\n"
        "Notes:\n"
        "  Only datasets present in ALL sources of an output PartType are written;\n"
        "  datasets missing from any source are skipped with a warning.\n"
        "  Header, ICs_parameters and Units are copied from the first input file.\n"
        "  NumPart_Total and NumPart_ThisFile are updated to the merged counts.\n"
        "  MPI parallelises reading; no parallel HDF5 required for writing.\n"
        "\n"
        "Examples:\n"
        "  # merge two spatially-split DM half-box files (both PartType1)\n"
        "  %s -o full.hdf5 half_lo.hdf5 half_hi.hdf5\n"
        "\n"
        "  # combine CDM and gas from separate files\n"
        "  %s -o combined.hdf5 dm.hdf5:1 gas.hdf5:0\n"
        "\n"
        "  # remap three region files all to PartType1\n"
        "  %s -o full.hdf5 a.hdf5:1 b.hdf5:1 c.hdf5:1\n",
        prog, prog, prog, prog);
    exit(0);
}

/* ================================================================
 * main
 * ================================================================ */
int main(int argc, char *argv[])
{
#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);
#endif

    memset(g_plan, 0, sizeof(g_plan));

    /* ── argument parsing ── */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            usage(argv[0]);
        } else if (!strcmp(argv[i], "-reindex")) {
            g_reindex = 1;
        } else if (!strcmp(argv[i], "-o") && i + 1 < argc) {
            strncpy(g_outfile, argv[++i], sizeof(g_outfile) - 1);
        } else {
            /* positional: input file, optionally with :TYPE suffix */
            if (g_n_inputs >= MAX_INPUTS) {
                fprintf(stderr, "ERROR: too many inputs (max %d)\n", MAX_INPUTS);
                exit(1);
            }
            InputSpec *sp = &g_inputs[g_n_inputs++];
            char *col = strrchr(argv[i], ':');
            /* Only treat as :TYPE if colon is followed by a single digit 0-5 */
            if (col && col[1] >= '0' && col[1] <= '5' && col[2] == '\0') {
                sp->remap = col[1] - '0';
                size_t len = (size_t)(col - argv[i]);
                if (len >= sizeof(sp->path)) len = sizeof(sp->path) - 1;
                memcpy(sp->path, argv[i], len);
                sp->path[len] = '\0';
            } else {
                strncpy(sp->path, argv[i], sizeof(sp->path) - 1);
                sp->remap = -1;
            }
        }
    }

    if (!g_outfile[0] || g_n_inputs == 0) {
        if (g_rank == 0)
            fprintf(stderr, "ERROR: need -o OUTPUT and at least one input file.\n");
        usage(argv[0]);
    }

    /* ── rank 0 scans inputs, builds g_plan ── */
    if (g_rank == 0)
        for (int i = 0; i < g_n_inputs; i++)
            scan_input(i);

    /* ── broadcast plan to all ranks (g_plan contains no HDF5 handles) ── */
#ifdef USE_MPI
    MPI_Bcast(g_plan, sizeof(g_plan), MPI_BYTE, 0, MPI_COMM_WORLD);
#endif

    /* ── print summary ── */
    PRINT0("Output           : %s\n", g_outfile);
#ifdef USE_MPI
    PRINT0("MPI ranks        : %d  (parallel reads, sequential writes)\n", g_size);
#endif
    PRINT0("Reindex IDs      : %s\n", g_reindex ? "yes (sequential uint64)" : "no (copy from source)");
    PRINT0("Inputs           : %d file(s)\n\n", g_n_inputs);
    for (int i = 0; i < g_n_inputs; i++) {
        if (g_inputs[i].remap >= 0)
            PRINT0("  %s  ->  PartType%d\n",
                   g_inputs[i].path, g_inputs[i].remap);
        else
            PRINT0("  %s  (keep original types)\n", g_inputs[i].path);
    }
    PRINT0("\n");

    /* ── compute dataset intersection per output type ─────────────────
     * A dataset is written to output PartTypeT only if every source
     * of that type has it.  Computed on all ranks (post-broadcast).
     * ─────────────────────────────────────────────────────────────── */
    char common_ds[MAX_PART_TYPES][MAX_DATASETS][NAME_LEN];
    int  n_common[MAX_PART_TYPES] = {0};

    for (int t = 0; t < MAX_PART_TYPES; t++) {
        OutPlan *op = &g_plan[t];
        if (op->n_src == 0) continue;

        /* seed with first source */
        n_common[t] = op->src[0].n_ds;
        for (int d = 0; d < op->src[0].n_ds; d++)
            strncpy(common_ds[t][d], op->src[0].ds[d].name, NAME_LEN - 1);

        /* intersect with each subsequent source */
        for (int s = 1; s < op->n_src; s++) {
            int nc = 0;
            for (int d = 0; d < n_common[t]; d++) {
                int found = 0;
                for (int e = 0; e < op->src[s].n_ds && !found; e++)
                    found = !strcmp(common_ds[t][d], op->src[s].ds[e].name);
                if (found)
                    strncpy(common_ds[t][nc++], common_ds[t][d], NAME_LEN - 1);
                else
                    PRINT0("Warning: PartType%d dataset '%s' missing in %s"
                           " — skipped\n",
                           t, common_ds[t][d], op->src[s].path);
            }
            n_common[t] = nc;
        }
    }

    /* ── per-type summary ── */
    hsize_t grand_total = 0;
    for (int t = 0; t < MAX_PART_TYPES; t++) {
        OutPlan *op = &g_plan[t];
        if (op->total_np == 0) continue;
        grand_total += op->total_np;
        PRINT0("  PartType%d  sources: %d  particles: %llu  datasets: %d\n",
               t, op->n_src, (unsigned long long)op->total_np, n_common[t]);
    }
    PRINT0("\nTotal particles  : %llu\n\n", (unsigned long long)grand_total);

    /* ── rank 0: create output file and pre-size all datasets ── */
    if (g_rank == 0) {
        hid_t fin0 = H5Fopen(g_inputs[0].path, H5F_ACC_RDONLY, H5P_DEFAULT);
        hid_t fout = H5Fcreate(g_outfile, H5F_ACC_TRUNC,
                                H5P_DEFAULT, H5P_DEFAULT);

        /* ---- Header ---- */
        hid_t hi = H5Gopen2(fin0, "Header", H5P_DEFAULT);
        hid_t ho = H5Gcreate2(fout, "Header",
                               H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        copy_all_attrs(hi, ho);
        H5Gclose(hi);

        /* update NumPart_Total, NumPart_ThisFile */
        unsigned npt[MAX_PART_TYPES] = {0};
        unsigned npt_hw[MAX_PART_TYPES] = {0};
        for (int t = 0; t < MAX_PART_TYPES; t++)
            npt[t] = (unsigned)g_plan[t].total_np;

        hsize_t dim6 = MAX_PART_TYPES;
        hid_t   sp6  = H5Screate_simple(1, &dim6, NULL);
        hid_t   at;

        for (int pass = 0; pass < 2; pass++) {
            const char *aname = pass == 0 ? "NumPart_Total" : "NumPart_ThisFile";
            if (H5Aexists(ho, aname) > 0) H5Adelete(ho, aname);
            at = H5Acreate2(ho, aname, H5T_NATIVE_UINT, sp6,
                            H5P_DEFAULT, H5P_DEFAULT);
            H5Awrite(at, H5T_NATIVE_UINT, npt);
            H5Aclose(at);
        }
        if (H5Aexists(ho, "NumPart_Total_HighWord") > 0) {
            H5Adelete(ho, "NumPart_Total_HighWord");
            at = H5Acreate2(ho, "NumPart_Total_HighWord", H5T_NATIVE_UINT, sp6,
                            H5P_DEFAULT, H5P_DEFAULT);
            H5Awrite(at, H5T_NATIVE_UINT, npt_hw);
            H5Aclose(at);
        }
        H5Sclose(sp6);
        H5Gclose(ho);

        /* copy ICs_parameters and Units verbatim */
        copy_attr_group(fin0, fout, "ICs_parameters");
        copy_attr_group(fin0, fout, "Units");
        H5Fclose(fin0);

        /* ---- pre-create PartType groups and pre-sized datasets ---- */
        for (int t = 0; t < MAX_PART_TYPES; t++) {
            OutPlan *op = &g_plan[t];
            if (op->total_np == 0 || n_common[t] == 0) continue;

            char pt[32]; snprintf(pt, sizeof(pt), "PartType%d", t);
            hid_t dg = H5Gcreate2(fout, pt,
                                   H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

            /* open first source to get types and copy per-dataset attributes */
            Source *s0 = &op->src[0];
            char s0_pt[32];
            snprintf(s0_pt, sizeof(s0_pt), "PartType%d", s0->src_type);
            hid_t s0f = H5Fopen(s0->path, H5F_ACC_RDONLY, H5P_DEFAULT);
            hid_t s0g = H5Gopen2(s0f, s0_pt, H5P_DEFAULT);

            for (int d = 0; d < n_common[t]; d++) {
                int is_ids = !strcmp(common_ds[t][d], "ParticleIDs");

                hid_t sds = H5Dopen2(s0g, common_ds[t][d], H5P_DEFAULT);
                hid_t fsp = H5Dget_space(sds);
                hid_t tp  = H5Dget_type(sds);

                int     ndim = H5Sget_simple_extent_ndims(fsp);
                hsize_t dims[MAX_DIMS];
                H5Sget_simple_extent_dims(fsp, dims, NULL);
                dims[0] = op->total_np;   /* expand first dim to merged total */

                /* when reindexing, always create ParticleIDs as uint64 to
                 * guarantee enough range for large merged particle counts */
                hid_t out_type = (g_reindex && is_ids) ? H5T_NATIVE_UINT64 : tp;
                hid_t out_sp = H5Screate_simple(ndim, dims, NULL);
                hid_t out_ds = H5Dcreate2(dg, common_ds[t][d], out_type, out_sp,
                                           H5P_DEFAULT, H5P_DEFAULT,
                                           H5P_DEFAULT);
                copy_all_attrs(sds, out_ds);

                H5Dclose(out_ds); H5Sclose(out_sp);
                H5Tclose(tp); H5Sclose(fsp); H5Dclose(sds);
            }
            H5Gclose(s0g); H5Fclose(s0f);
            H5Gclose(dg);
        }
        H5Fclose(fout);
    }
#ifdef USE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif

    /* ── write phase ─────────────────────────────────────────────────
     * For each output PartType, iterate over contributing sources.
     * Each source occupies a contiguous block [src_offset, src_offset+np)
     * in the output dataset.  Within that block each rank owns slice
     * [local_start, local_start+local_count).
     * ─────────────────────────────────────────────────────────────── */
    for (int t = 0; t < MAX_PART_TYPES; t++) {
        OutPlan *op = &g_plan[t];
        if (op->total_np == 0 || n_common[t] == 0) continue;

        char pt[32]; snprintf(pt, sizeof(pt), "PartType%d", t);

        /* base ID for this output type when reindexing:
         * all particles of types 0..t-1 come first */
        hsize_t global_type_offset = 0;
        if (g_reindex)
            for (int tt = 0; tt < t; tt++)
                global_type_offset += g_plan[tt].total_np;

        hsize_t src_offset = 0;   /* write offset within this output type */

        for (int s = 0; s < op->n_src; s++) {
            Source *src = &op->src[s];

            /* this rank's slice of the source */
            hsize_t base        = src->np / (hsize_t)g_size;
            hsize_t local_start = (hsize_t)g_rank * base;
            hsize_t local_count = (g_rank < g_size - 1) ? base
                                                         : src->np - local_start;

            /* open source file and read local slice of each common dataset */
            char src_pt[32];
            snprintf(src_pt, sizeof(src_pt), "PartType%d", src->src_type);
            hid_t fin = H5Fopen(src->path, H5F_ACC_RDONLY, H5P_DEFAULT);
            hid_t sg  = H5Gopen2(fin, src_pt, H5P_DEFAULT);

            void  *rbufs[MAX_DATASETS] = {NULL};
            int    rndim[MAX_DATASETS];
            hsize_t rdims[MAX_DATASETS][MAX_DIMS];

            for (int d = 0; d < n_common[t]; d++) {
                int is_ids = !strcmp(common_ds[t][d], "ParticleIDs");

                /* when reindexing, generate sequential IDs instead of
                 * reading from source — avoids ID collisions across files
                 * that used different GridRes/GridRes_out */
                if (g_reindex && is_ids) {
                    rndim[d]    = 1;
                    rdims[d][0] = src->np;
                    if (local_count > 0) {
                        hsize_t start_id = global_type_offset
                                           + src_offset + local_start;
                        uint64_t *ids = malloc(local_count * sizeof(uint64_t));
                        for (hsize_t p = 0; p < local_count; p++)
                            ids[p] = start_id + p;
                        rbufs[d] = ids;
                    }
                    continue;   /* skip file read for this dataset */
                }

                hid_t ds  = H5Dopen2(sg, common_ds[t][d], H5P_DEFAULT);
                hid_t fsp = H5Dget_space(ds);
                hid_t tp  = H5Dget_type(ds);
                hid_t ntp = H5Tget_native_type(tp, H5T_DIR_ASCEND);
                H5Tclose(tp);

                rndim[d] = H5Sget_simple_extent_ndims(fsp);
                H5Sget_simple_extent_dims(fsp, rdims[d], NULL);

                size_t esz = H5Tget_size(ntp);
                for (int k = 1; k < rndim[d]; k++) esz *= (size_t)rdims[d][k];

                if (local_count > 0) {
                    rbufs[d] = malloc(local_count * esz);
                    hsize_t start[MAX_DIMS] = {0}, cnt[MAX_DIMS];
                    start[0] = local_start; cnt[0] = local_count;
                    for (int k = 1; k < rndim[d]; k++) cnt[k] = rdims[d][k];
                    H5Sselect_hyperslab(fsp, H5S_SELECT_SET,
                                        start, NULL, cnt, NULL);
                    hsize_t mdims[MAX_DIMS];
                    mdims[0] = local_count;
                    for (int k = 1; k < rndim[d]; k++) mdims[k] = rdims[d][k];
                    hid_t msp = H5Screate_simple(rndim[d], mdims, NULL);
                    H5Dread(ds, ntp, msp, fsp, H5P_DEFAULT, rbufs[d]);
                    H5Sclose(msp);
                }
                H5Tclose(ntp); H5Sclose(fsp); H5Dclose(ds);
            }
            H5Gclose(sg); H5Fclose(fin);

            /* token-passing write: ranks write one at a time */
            for (int r = 0; r < g_size; r++) {
                if (g_rank == r && local_count > 0) {
                    hsize_t woff = src_offset + local_start;

                    hid_t fout = H5Fopen(g_outfile, H5F_ACC_RDWR, H5P_DEFAULT);
                    hid_t dg   = H5Gopen2(fout, pt, H5P_DEFAULT);

                    for (int d = 0; d < n_common[t]; d++) {
                        if (!rbufs[d]) continue;
                        int is_ids = !strcmp(common_ds[t][d], "ParticleIDs");

                        hid_t ds  = H5Dopen2(dg, common_ds[t][d], H5P_DEFAULT);
                        hid_t fsp = H5Dget_space(ds);
                        /* for reindexed IDs: buffer is uint64, output dataset
                         * is uint64 — use native uint64 directly */
                        hid_t ntp;
                        if (g_reindex && is_ids) {
                            ntp = H5Tcopy(H5T_NATIVE_UINT64);
                        } else {
                            hid_t tp = H5Dget_type(ds);
                            ntp = H5Tget_native_type(tp, H5T_DIR_ASCEND);
                            H5Tclose(tp);
                        }

                        hsize_t start[MAX_DIMS] = {0}, cnt[MAX_DIMS];
                        start[0] = woff; cnt[0] = local_count;
                        for (int k = 1; k < rndim[d]; k++) cnt[k] = rdims[d][k];
                        H5Sselect_hyperslab(fsp, H5S_SELECT_SET,
                                            start, NULL, cnt, NULL);
                        hsize_t mdims[MAX_DIMS];
                        mdims[0] = local_count;
                        for (int k = 1; k < rndim[d]; k++) mdims[k] = rdims[d][k];
                        hid_t msp = H5Screate_simple(rndim[d], mdims, NULL);
                        H5Dwrite(ds, ntp, msp, fsp, H5P_DEFAULT, rbufs[d]);

                        H5Sclose(msp); H5Sclose(fsp);
                        H5Tclose(ntp); H5Dclose(ds);
                    }
                    H5Gclose(dg); H5Fclose(fout);
                }
#ifdef USE_MPI
                MPI_Barrier(MPI_COMM_WORLD);
#endif
            }

            /* free read buffers */
            for (int d = 0; d < n_common[t]; d++) {
                if (rbufs[d]) { free(rbufs[d]); rbufs[d] = NULL; }
            }

            src_offset += src->np;
            PRINT0("  PartType%d  source %d/%d  (%s)  : %llu particles written\n",
                   t, s + 1, op->n_src, src->path,
                   (unsigned long long)src->np);
        }
    }

    PRINT0("\nWritten to       : %s\n", g_outfile);

#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
