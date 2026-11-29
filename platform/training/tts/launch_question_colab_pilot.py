"""Launch the frozen private pilot inside the already connected Colab VM.

Run only after the owner approves dependency installation and private Drive use.
The public resource-check notebook is merely a temporary execution surface: it
cannot save changes. Research source, recordings, logs and weights stay private.
This avoids allocating a second GPU just to change the notebook document.
"""
import hashlib
import json
from pathlib import Path
import traceback


def main():
    from google.colab import drive

    drive.mount('/content/drive')
    folder = Path('/content/drive/MyDrive/AzCall-backup/tts/research/question-sft-owner-v3')
    source = folder / 'question_pilot.ipynb'
    expected = '6447ec946b1eacaa97156f049a344779c3ed283595bd57465a9406694de988b8'
    raw = source.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    assert actual == expected, 'Notebook source changed; inspect before execution'
    notebook = json.loads(raw)
    namespace = {'__name__': '__avaz_colab_pilot__'}
    journal = []
    print('AVAZ_COLAB_PILOT_START', actual, flush=True)
    try:
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] != 'code':
                continue
            code = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            code_hash = hashlib.sha256(code.encode()).hexdigest()
            if index == 2:
                assert code.count('START_GPU_PILOT = False') == 1
                # Explicit owner approval was received immediately before launch.
                code = code.replace('START_GPU_PILOT = False', 'START_GPU_PILOT = True')
                # Release only after the launch journal has also been persisted.
                assert code.count('RELEASE_GPU_AFTER_SUCCESS = True') == 1
                code = code.replace('RELEASE_GPU_AFTER_SUCCESS = True', 'RELEASE_GPU_AFTER_SUCCESS = False')
            print('AVAZ_CODE_CELL_START', index, code_hash, flush=True)
            exec(compile(code, f'private-pilot-cell-{index}', 'exec'), namespace)
            journal.append({'cell': index, 'original_source_sha256': code_hash, 'completed': True})
            destination = namespace.get('DRIVE_RUN')
            if destination is not None:
                (destination / 'launcher_journal.json').write_text(json.dumps({
                    'notebook_sha256': actual, 'owner_approved_gpu_toggle': True,
                    'release_deferred_until_launcher_journal_saved': True,
                    'cells': journal, 'naturalness_verified': False,
                }, indent=2) + '\n')
        assert (namespace['DRIVE_RUN'] / 'colab_complete.json').is_file()
        from google.colab import runtime
        runtime.unassign()
    except BaseException:
        destination = namespace.get('DRIVE_RUN')
        if destination is not None and destination.is_dir():
            (destination / 'launcher_failure.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
