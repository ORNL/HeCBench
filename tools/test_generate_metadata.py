import unittest

from generate_metadata import parse_benchmark_call


class ParseBenchmarkCallTests(unittest.TestCase):
    def test_ignores_calls_in_comments_and_other_commands(self):
        text = '''
            # add_hecbench_benchmark(CATEGORIES math)
            #[=[ add_hecbench_benchmark(CATEGORIES rng) ]=]
            message("add_hecbench_benchmark(CATEGORIES imaging)")
            message([[add_hecbench_benchmark(CATEGORIES signal)]])
            ADD_HECBENCH_BENCHMARK(CATEGORIES ml)
            add_hecbench_benchmark(CATEGORIES graph)
        '''
        self.assertEqual(parse_benchmark_call(text), {"CATEGORIES": ["ml"]})

    def test_keeps_test_arguments_out_of_categories(self):
        text = r'''
            add_hecbench_benchmark(
                NAME example
                CATEGORIES math ml # )
                #[=[ TEST_ARGS ignored ) ]=]
                TEST_REGEX [=[PASS (#)]=]
                TEST_ARGS "say \"hello\"" 1
            )
        '''
        self.assertEqual(
            parse_benchmark_call(text),
            {
                "NAME": ["example"],
                "CATEGORIES": ["math", "ml"],
                "TEST_REGEX": ["PASS (#)"],
                "TEST_ARGS": [r'say \"hello\"', "1"],
            },
        )

    def test_only_commented_calls(self):
        self.assertEqual(
            parse_benchmark_call("# add_hecbench_benchmark(CATEGORIES math)"), {}
        )


if __name__ == "__main__":
    unittest.main()
