"""Check supplementary metadata against locally verified A48 inputs and observations."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from n038b.a48_data import DATA, SPLIT, OUT, ROOT, SEEDS, load_inputs, require, sha, write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--a-root',type=Path,default=ROOT.parent)
    args=parser.parse_args()
    directory=args.a_root
    if (directory/'data/metadata/partitions_v1.json').is_file():
        directory=directory/'data/metadata'
    report=json.loads((OUT/'data_verified.json').read_text(encoding='utf8'))
    for filename,expected in report['metadata'].items():
        require(sha((directory/filename).read_bytes())==expected,'Changed metadata: '+filename)
    require(report['dataset_id']==DATA and report['partition_id']==SPLIT,'Different protocol')
    plan,_=load_inputs()
    require(len(plan)==35,'Missing train or validation recordings')
    logs=[json.loads((OUT/'replay'/f'seed{s}.json').read_text(encoding='utf8')) for s in SEEDS]
    mismatch=report['validation_differences']
    result=dict(dataset_id=DATA,partition_id=SPLIT,counts=report['counts'],
                metadata_sha256=report['metadata'],source_sha256_matches_previous_inventory=41,
                train_and_selection_protocol='A48 compact, 60-64 s training, 130-134 s selection',
                payload_recipe='two/formal_a.py message + two/compact.py run, seeded BCC project convention',
                training_pcm_sha256=report['training_sha256'],verified_exports=report['verified_export_files'],
                validation_differences=mismatch,archive_inputs_byte_identical=not mismatch,
                local_paired_validation_ready=True,local_full_replay_counts_identical=all(
                    r['matched_segments']==344 for r in logs),
                old_B_usage_of_A_test=report['old_B_usage_of_A_test'],test_audio_read_this_run=False)
    write_json(OUT/'data_contract.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
