**Group Information**
Full Name: Ebru Çağlar / Sudenaz Kızılçay
Student ID: B231202064 / B231202050


**Project Structure**

For the program to run correctly, the following folder structure must be preserved:

Files/
│
├── Grammar.txt
├── ActionTable.txt
└── GotoTable.txt

TestCases/
│
├── input1.txt
├── input2.txt
├── ...
└── input9.txt

**How to Compile and Run (Visual Studio)**
This project is developed as a Visual Studio Solution. To test the parser:

1. **Open the Project:** Open the "HW1/main/main.sln" file using Visual Studio.
2. **Build the Solution:** Go to the **Build** menu and select **Build Solution** (or press "Ctrl+Shift+B").
3. **Run the Program:** Go to the **Debug** menu and select **Start Without Debugging** (or press "Ctrl+F5").
4. **Execution:** The program will automatically process all 9 input files located in the "TestCases/" directory.
5. **Outputs:** The results for each test case ("output1.txt" to "output9.txt") will be generated in the project's main directory.


**Features**
Trace Table

For each input, the program generates a detailed trace table including:

Stack state
Input symbols
Performed actions (Shift / Reduce)
Parse Tree

For successfully parsed expressions:

A hierarchical parse tree is generated
The structure visually represents the grammar rules


**Error Handling**
Syntax Error:
If the input expression is invalid, the program terminates and displays "SYNTAX ERROR".
Unknown Token:
If the input contains undefined or invalid characters, the program displays an "Unknown Token" error.


**Output Files**

For each test case, the generated outputs are saved in the main directory as:

output1.txt - output9.txt
