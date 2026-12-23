import unittest

import r_runtime
from r_runtime import (
    BudgetExceededError,
    ModelError,
    RRuntimeError,
    RunCancelledError,
    SandboxError,
    ToolError,
    ToolRegistrationError,
)


class ErrorHierarchyTests(unittest.TestCase):
    def test_all_public_errors_subclass_runtime_error(self):
        for error in (
            ModelError, ToolError, ToolRegistrationError, SandboxError,
            BudgetExceededError, RunCancelledError,
        ):
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, RRuntimeError))
                self.assertTrue(issubclass(error, RuntimeError))
                self.assertIsInstance(error("x"), RRuntimeError)
                self.assertIsInstance(error("x"), RuntimeError)

    def test_codes_and_optional_attributes(self):
        self.assertEqual(ModelError("x").code, "model_error")
        self.assertIsNone(ModelError("x").status_code)
        self.assertEqual(ToolError("x").code, "tool_error")
        self.assertEqual(ToolRegistrationError("x").code, "tool_registration")
        self.assertEqual(SandboxError("x").code, "sandbox_error")
        self.assertIsInstance(SandboxError("x"), ToolError)
        budget = BudgetExceededError("limit", code="turn_limit")
        self.assertEqual(budget.code, "turn_limit")
        self.assertIsNone(budget.checkpoint)
        self.assertEqual(RunCancelledError("stop").code, "cancelled")
        self.assertEqual(RRuntimeError("x").code, "runtime_error")
        self.assertEqual(r_runtime.ModelError, ModelError)


if __name__ == "__main__":
    unittest.main()
