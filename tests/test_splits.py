"""Leakage tests: who is allowed on which side of each split."""
import numpy as np
from har.datasets import concat
from har.splits import p1_random, p2_subject, p3_cross
from conftest import make_fake


def test_p2_no_subject_in_both_train_and_test(fake):
    for f in p2_subject(fake, seed=0):
        assert not set(fake.group[f.train]) & set(fake.group[f.test])


def test_p2_is_leave_one_subject_out(fake):
    folds = p2_subject(fake, seed=0)
    assert len(folds) == len(np.unique(fake.group))
    assert all(len(np.unique(fake.group[f.test])) == 1 for f in folds)


def test_validation_subjects_never_in_test_and_never_in_train(fake):
    for f in p2_subject(fake, seed=1, n_val_subjects=3):
        v, t, tr = (set(fake.group[i]) for i in (f.val, f.test, f.train))
        assert v and not v & t and not v & tr


def test_grouped_kfold_covers_each_person_once(fake):
    folds = p2_subject(fake, seed=0, n_folds=4)
    tested = [g for f in folds for g in np.unique(fake.group[f.test])]
    assert sorted(tested) == sorted(np.unique(fake.group))
    for f in folds:
        assert not set(fake.group[f.train]) & set(fake.group[f.test])


def test_p3_trains_on_source_tests_on_target_val_from_source():
    ds = concat(make_fake(8, dataset_id=0), make_fake(6, dataset_id=1, seed=1))
    f = p3_cross(ds, source_id=0, seed=0)[0]
    assert set(ds.dataset[f.train]) == {0} and set(ds.dataset[f.val]) == {0}
    assert set(ds.dataset[f.test]) == {1}
    assert not set(ds.group[f.val]) & set(ds.group[f.train])


def test_p1_is_stratified_disjoint_and_mixes_people(fake):
    f = p1_random(fake, seed=0)[0]
    assert not set(f.train) & set(f.test) and not set(f.val) & set(f.test)
    assert 0.18 < len(f.test) / len(fake) < 0.22
    # P1 SHOULD leak people across sides - that is exactly what the study measures.
    assert set(fake.group[f.train]) & set(fake.group[f.test])
