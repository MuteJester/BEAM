/**
 * @file direction.h
 * @brief The two directions a model is read in.
 *
 * Internal to src/native/. Not a public header and not installed.
 */
#ifndef BEAM_INTERNAL_DIRECTION_H
#define BEAM_INTERNAL_DIRECTION_H

/*
 * A model is the product of two directional experts, and keeps one table of
 * each kind per direction. Anything that reads or writes one of those tables
 * says which it means by taking a `BeamDir`, so a signature shows that the
 * argument is a direction and a debugger prints its name.
 *
 * The values are the tables' indices -- `m->sp_lp[BEAM_BWD]` -- and the order
 * the two are stored in, so they do not move. A loop over both stays a loop
 * over `uint32_t d < BEAM_DIRS`.
 */
typedef enum {
    BEAM_FWD = 0,   /* N-anchored: indexes by distance from the front */
    BEAM_BWD = 1    /* C-anchored: indexes by distance from the back  */
} BeamDir;

#define BEAM_DIRS   2u

#endif /* BEAM_INTERNAL_DIRECTION_H */
