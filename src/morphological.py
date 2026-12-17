#!/usr/bin/env python3

# This code is part of the SHALLOW benchmark, which aims to analyze hallucinations in ASR systems.
# The code is licensed under the Apache License CC-BY-SA 4.0
# You may not use this file except in compliance with the License.

# Script: morphological.py
# Modified by: Nadine El-Mufti (2026)

import language_tool_python
import benepar
import spacy
import re


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

CHUNK_WORDS = 40
_LABEL = re.compile(r'\(([A-Z]+)')


def _label_set(text, nlp):
    """All phrase and part-of-speech labels found anywhere in the text,
    parsed in windows of 40 words so that no single parse is too long."""
    words = text.split()
    labels = set()
    for i in range(0, len(words), CHUNK_WORDS):
        try:
            doc = nlp(' '.join(words[i:i + CHUNK_WORDS]))
        except Exception:
            continue
        for sent in doc.sents:
            labels.update(_LABEL.findall(sent._.parse_string or ''))
    return labels


def _get_structural_divergence(ref, hyp, nlp):
    """
    Measure syntactic divergence between ref and hyp over the whole transcript.
    Returns a float in [0, 1]: 0 = identical structure, 1 = completely different.

    Method: Jaccard distance on the pooled sets of phrase and part-of-speech
    labels (NP, VP, NN, VB, etc.) from constituency parses (benepar) of
    40-word windows covering the full reference and hypothesis.
    """
    ref_labels = _label_set(ref, nlp)
    hyp_labels = _label_set(hyp, nlp)
    if not ref_labels and not hyp_labels:
        return 0.0
    return 1.0 - len(ref_labels & hyp_labels) / len(ref_labels | hyp_labels)


def _get_grammar_errors(text, tool):
    """
    Run LanguageTool on text and categorize errors into spelling, grammar,
    and punctuation counts.
    """
    try:
        matches = tool.check(text)
    except Exception:
        return {
            'total_errors': 0,
            'error_categories': {'spelling': 0, 'grammar': 0, 'punctuation': 0}
            }

    spelling = grammar = punctuation = 0

    for match in matches:
        cat     = match.category.lower() if match.category else ''
        rule_id = match.ruleId.lower()   if match.ruleId   else ''
        if 'spell' in cat or 'typo' in cat or 'misspell' in rule_id:
            spelling += 1
        elif 'punct' in cat or 'comma' in cat or 'period' in cat:
            punctuation += 1
        else:
            grammar += 1

    return {
        'total_errors': spelling + grammar + punctuation,
        'error_categories': {
            'spelling':    spelling,
            'grammar':     grammar,
            'punctuation': punctuation
            }
        }


# -----------------------------------------------------------------------------
# MorphologicalAnalyzer
# -----------------------------------------------------------------------------

class MorphologicalAnalyzer:
    """
    Analyzes morphological hallucinations using LanguageTool + benepar.
    Both tools are initialized once and reused across all examples to avoid
    per-call Java restarts and model reloads.
    """

    def __init__(self, grammar_tool_language='en-US', language_model='en_core_web_sm'):
        # Load spacy + benepar
        try:
            self.nlp = spacy.load(language_model)
            if 'benepar' not in self.nlp.pipe_names:
                self.nlp.add_pipe('benepar', config={'model': 'benepar_en3'})
        except Exception as e:
            print(f'  Warning: spacy/benepar init failed: {e}')
            print('  Structural divergence will be 0 for all examples.')
            self.nlp = None

        # Initialize LanguageTool
        try:
            self.grammar_tool = language_tool_python.LanguageTool(grammar_tool_language)
            print(f'  LanguageTool initialized for {grammar_tool_language}')
        except Exception as e:
            print(f'  Warning: LanguageTool init failed: {e}')
            print('  Grammar errors will be 0 for all examples.')
            self.grammar_tool = None

    def morphological_hallucination_score(self, ref, hyp):
        """
        Compute morphological hallucination score for a ref/hyp pair.
        Returns dict with structural_divergence and grammatical_errors.
        """
        if self.nlp is not None and ref.strip() and hyp.strip():
            structural_divergence = _get_structural_divergence(ref, hyp, self.nlp)
        else:
            structural_divergence = 0.0

        if self.grammar_tool is not None and hyp.strip():
            grammatical_errors = _get_grammar_errors(hyp, self.grammar_tool)
        else:
            grammatical_errors = {
                'total_errors': 0,
                'error_categories': {'spelling': 0, 'grammar': 0, 'punctuation': 0}
                }

        return {
            'structural_divergence': structural_divergence,
            'grammatical_errors':    grammatical_errors
            }

    def __call__(self, ref, hyp):
        return self.morphological_hallucination_score(ref, hyp)

    def close(self):
        """Cleanly shut down the LanguageTool Java process."""
        if self.grammar_tool is not None:
            try:
                self.grammar_tool.close()
            except Exception:
                pass