
from streamlit.testing.v1 import AppTest

# Load the Streamlit application
app = AppTest.from_file(
    "tourism_project/deployment/app.py",
    default_timeout=90
).run()

# Verify the application loads successfully
assert not app.exception
assert not app.error

print("Application loaded successfully.")

# Test prediction with valid inputs
app.number_input[2].set_value(3)
app.number_input[3].set_value(1)

app.button[0].click().run()

assert not app.exception
assert app.success

print("Prediction completed successfully.")
print(app.success[0].value)

# Test prediction with invalid inputs
app.number_input[2].set_value(1)

app.button[0].click().run()

assert not app.exception
assert app.error
assert "adult" in app.error[0].value

print("Invalid input handled successfully.")
print("All smoke tests passed successfully.")
