// The entry of each test compiled in a group: LLMX_GROUP_TEST names the namespace that holds the test's own main (docs/TESTS.md, Tests compiled in a group).
namespace LLMX_GROUP_TEST {
int main();
}

int main() { return LLMX_GROUP_TEST::main(); }
