from predict import predict_salary
import os


def clear_screen():
    os.system("cls" if os.name == "nt" else "clear")


def display_menu():
    clear_screen()
    print("\n" + "=" * 50)
    print("           EMPLOYEE SALARY PREDICTOR")
    print("=" * 50)
    print("1. Predict Salary")
    print("2. Exit")
    print("=" * 50)


def main():
    while True:
        display_menu()
        choice = input("Enter Your Choice: ").strip()

        if choice == "1":
            clear_screen()

            salary = predict_salary()

            print("\n" + "=" * 50)
            print(f"Predicted Salary: {salary}")
            print("=" * 50)

            input("\nPress Enter to return to Main Menu...")

        elif choice == "2":
            clear_screen()
            print("\nThank You for Using Employee Salary Predictor!")
            print("Goodbye!")
            break

        else:
            print("\nInvalid Choice! Please Try Again.")
            input("Press Enter to continue...")


if __name__ == "__main__":
    main()