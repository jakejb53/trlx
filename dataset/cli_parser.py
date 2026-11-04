"""argparse parser shared by both CLIs: an argument error shows the full help.

Shared like env.py and io.py so `trlx` and `dataset` behave the same way. A
command run bare, or with required arguments missing, is usually someone
finding out what the command does. Stock argparse answers with the usage line
and the error only; this parser prints the complete help (description,
options, examples) first, then the error, and still exits 2. `-h` output and
valid invocations are unchanged. Subparsers created through add_subparsers
inherit this class automatically, since argparse defaults parser_class to the
parent's type.
"""

import argparse
import sys


class ArgumentParser(argparse.ArgumentParser):
    # Help goes to stderr with the error so a bare invocation reads as one
    # answer; stdout stays clean for the commands that print results there.
    def error(self, message):
        self.print_help(sys.stderr)
        self.exit(2, f"\n{self.prog}: error: {message}\n")
