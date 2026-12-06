from risikosim import format as fmt


def test_euro_deutsch():
    assert fmt.euro(1234.5) == "1.234,50 €"
    assert fmt.euro(-12.3, vorzeichen=True) == "-12,30 €"
    assert fmt.euro(5, vorzeichen=True) == "+5,00 €"


def test_prozent_deutsch():
    assert fmt.prozent(0.1234) == "12,3 %"
    assert fmt.prozent(-0.05, vorzeichen=True) == "-5,0 %"
